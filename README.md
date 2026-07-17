# math-rl — a competition-math model via verifiable-reward RL

Goal: take an open math model and make it measurably better at competition /
benchmark math (MATH, GSM8K, AMC/AIME) by training it against a **verifier**,
not against more text. The training signal is ground truth — "was the final
answer actually correct" — so improvement compounds instead of plateauing.

This is the buildable, Kaggle-sized version of the "Dantzig" idea: naive
attempts at scale, filtered by a verifier, and the survivors become the next
training batch.

## The ladder

| Stage | What | Status |
|---|---|---|
| **0. Baseline + verifier** | Measure the starting line. Sample k solutions, check answers with `math_verify`, report acc@1 / pass@k. | ✅ `eval_baseline.py` / `stage0_baseline.ipynb` |
| **2. GRPO (RLVR)** | RL with reward = the Stage-0 verifier. The self-improvement flywheel. | ✅ `stage2_grpo.ipynb` |

We skip a separate Stage-1 SFT: the Qwen2.5-Math instruct base is already strong
enough for direct R1-zero-style GRPO. The verifier built in Stage 0 IS the Stage-2
reward function — build once, reuse.

**Baseline (Qwen2.5-Math-1.5B-Instruct, MATH-500, k=8, Kaggle T4):
`acc@1 = 0.693`, `pass@8 = 0.825`.** The ~13-pt gap is the RL headroom GRPO targets.

### Kaggle T4 gotchas (the hard-won ones)
- No bf16 → `dtype='float16'`.
- FlashInfer's attention kernels crash at runtime on T4, and this vLLM build
  ignores `VLLM_ATTENTION_BACKEND` → `pip uninstall -y flashinfer-python flashinfer`
  (vLLM falls back to Triton) and run with `enforce_eager=True`. Stage 2 sidesteps
  all of this by using Transformers generation (`use_vllm=False`).

## Why these choices

- **Base: `Qwen2.5-Math`** — strongest open competition-math base; 1.5B both
  samples and trains on one 16 GB GPU. Move to 7B-QLoRA for a higher ceiling.
- **Verifier: `math_verify`** — symbolic/LaTeX answer equivalence, not string
  match. The clean oracle that makes competition math the right first target.
- **RL: GRPO** — the "R1-zero on Qwen-Math-1.5B" recipe fits a single GPU.

## Run Stage 0 on Kaggle

1. New Kaggle Notebook → Accelerator = **GPU P100** (or T4), **Internet = ON**
   (needs phone-verified account — same gotcha as the Orbit Wars setup).
2. Upload this folder, or paste `eval_baseline.py` into a cell.
3. ```bash
   pip install -r requirements.txt
   python eval_baseline.py --dataset math500 --k 8 --limit 200
   ```
4. Read `acc@1` / `pass@8`. That number is the line everything else has to beat.

Quick sanity run: `--dataset gsm8k --limit 50 --k 4` (finishes in a couple min).

## Notes / gotchas

- 16 GB VRAM: 1.5B in bf16 is comfortable. For 7B, lower `--gpu-mem`/`--max-model-len`.
- Kaggle sessions cap at ~9h and ~30h/week — checkpoint LoRA adapters to
  `/kaggle/working` (or push to the HF Hub) before a session times out.
- `pass@k` here = "any of k correct" (a quick upper-bound signal); `acc@1` is
  the honest single-shot number to track.
