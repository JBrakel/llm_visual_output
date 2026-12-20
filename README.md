# llm_visual_output

Side-by-side live token generation: **Baseline (left)** vs **FlashVQ (right)**.
Both run greedy decoding on the local GPU and show tokens as they are generated,
plus TTFT, tok/s, ms/token, and whether the two token sequences match.

## Files
- `app.py`: Gradio UI, streaming, timing, output comparison
- `backends.py`: model loading. **Plug in FlashVQ kernels in `load_flashvq()`**
- `requirements.txt`: pinned to work with the system torch 2.5.1

## Setup (done once)
```bash
python3 -m venv --system-site-packages .venv   # reuses system torch 2.5.1
source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login                          # Llama-2 is gated
```
`transformers` must stay < 5 (5.x needs torch >= 2.6).

## Run
```bash
source .venv/bin/activate
python3 app.py --model TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T --fp16
python3 app.py                                 # Llama-2-7B, 4-bit NF4
```
Open http://localhost:7860 (from the Mac: forward port 7860 via VS Code's Ports tab
or `ssh -L 7860:localhost:7860 ...`).

Fully offline: prefix with `HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False`.

## Notes
- **12 GB GPU:** Llama-2-7B fp16 (~13.5 GB) does not fit, so it runs 4-bit by default.
  TinyLlama fits in fp16 (two copies, ~4.4 GB).
- **Timing:** by default both run in parallel and share the GPU, so their numbers are only
  relative to each other. Tick "One after another" for clean per-model timings. The real
  latency numbers still come from the kernel benchmarks.
- **Correctness:** VQ is lossy, so outputs diverging late is expected. Divergence within
  the first few tokens points to a bug.
- **Downloads** (flaky network): `HF_HUB_DISABLE_XET=1 huggingface-cli download <model>
  --include "*.safetensors" "*.json" "tokenizer.model"`. Rerunning it resumes.
