"""
Stage 0: baseline + verifier harness for competition math on Kaggle.

What it does:
  1. Loads an open math model (default Qwen2.5-Math-1.5B-Instruct) with vLLM.
  2. Samples k solutions per problem on a benchmark (MATH-500 or GSM8K).
  3. Verifies each final answer against the gold answer with `math_verify`
     (LaTeX/symbolic equivalence, not string match).
  4. Reports acc@1 and pass@k, and writes a per-problem JSONL log.

This is the measured starting line. Every later stage (SFT, GRPO) is judged
by whether it moves these numbers. The verifier here is the SAME reward signal
the RL loop will use later -- build it once, reuse it everywhere.

Run on Kaggle (GPU, Internet ON):
    pip install -r requirements.txt
    python eval_baseline.py --dataset math500 --k 8 --limit 200
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Kaggle T4 (sm_75) fixes, before vllm imports / the engine starts:
# (1) Use vLLM's native sampler (the FlashInfer sampler misbehaves here).
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
# (2) FlashInfer's attention kernels crash at runtime on Turing/T4 with
# 'BatchPrefillWithPagedKVCache ... invalid argument', and this vLLM build ignores
# VLLM_ATTENTION_BACKEND, so we can't switch backend via env. Remove FlashInfer ->
# vLLM falls back to its Triton attention backend, which runs on T4. (The engine
# runs in a subprocess that re-imports from disk, so uninstalling here suffices.)
try:
    import flashinfer  # noqa: F401

    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y",
                    "flashinfer-python", "flashinfer"], check=False)
except ImportError:
    pass

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from math_verify import parse, verify

SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def load_problems(name: str, limit: int):
    """Return a list of {'problem': str, 'gold': str} for the chosen benchmark."""
    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"problem": r["problem"], "gold": r["answer"]} for r in ds]
    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        # gsm8k gold looks like "...\n#### 42"; keep the part after ####.
        rows = [
            {"problem": r["question"], "gold": r["answer"].split("####")[-1].strip()}
            for r in ds
        ]
    else:
        raise ValueError(f"unknown dataset: {name}")
    return rows[:limit] if limit else rows


def extract_answer(text: str):
    """Parse the model's final answer. Prefer math_verify; fall back to \\boxed{}."""
    parsed = parse(text)
    if parsed:
        return parsed
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    return parse(f"${m[-1]}$") if m else None


def parse_gold(gold: str):
    """Parse a gold answer string; try raw then math-mode wrapping."""
    return parse(gold) or parse(f"${gold}$")


def is_correct(gold_parsed, completion: str) -> bool:
    pred = extract_answer(completion)
    if not gold_parsed or not pred:
        return False
    try:
        return bool(verify(gold_parsed, pred))
    except Exception:
        return False


def pass_at_k(correct_flags) -> float:
    """1.0 if any of the k samples for this problem is correct, else 0.0."""
    return 1.0 if any(correct_flags) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--dataset", default="math500", choices=["math500", "gsm8k"])
    ap.add_argument("--k", type=int, default=8, help="samples per problem")
    ap.add_argument("--limit", type=int, default=200, help="0 = full set")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--dtype", default="float16",
                    help="Kaggle T4/P100 lack bf16; use 'bfloat16' only on A100/L4+")
    ap.add_argument("--enforce-eager", default=True,
                    action=argparse.BooleanOptionalAction,
                    help="skip CUDA-graph capture (robust on T4)")
    ap.add_argument("--out", default="baseline_results.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    problems = load_problems(args.dataset, args.limit)
    print(f"Loaded {len(problems)} problems from {args.dataset}")

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": p["problem"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in problems
    ]

    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
    )
    sampling = SamplingParams(
        n=args.k,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
    )

    outputs = llm.generate(prompts, sampling)

    n_correct_samples = 0
    n_total_samples = 0
    pass_k_sum = 0.0
    records = []

    for prob, out in zip(problems, outputs):
        gold_parsed = parse_gold(prob["gold"])
        completions = [o.text for o in out.outputs]
        flags = [is_correct(gold_parsed, c) for c in completions]
        n_correct_samples += sum(flags)
        n_total_samples += len(flags)
        pass_k_sum += pass_at_k(flags)
        records.append(
            {
                "problem": prob["problem"],
                "gold": prob["gold"],
                "correct_flags": flags,
                "first_completion": completions[0],
            }
        )

    n = len(problems)
    acc1 = n_correct_samples / n_total_samples  # avg per-sample accuracy ~ acc@1
    passk = pass_k_sum / n

    Path(args.out).write_text("\n".join(json.dumps(r) for r in records))

    print("\n==== Stage 0 baseline ====")
    print(f"model      : {args.model}")
    print(f"dataset    : {args.dataset}  (n={n}, k={args.k})")
    print(f"acc@1      : {acc1:.3f}")
    print(f"pass@{args.k:<5}: {passk:.3f}")
    print(f"elapsed    : {time.time() - t0:.0f}s")
    print(f"log written: {args.out}")


if __name__ == "__main__":
    main()
