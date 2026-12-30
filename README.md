# llm_visual_output

Side-by-side live token generation: **Baseline (left)** vs **FlashVQ (right)**.
Both run greedy decoding on the local GPU and show tokens as they are generated,
plus TTFT, tok/s, ms/token, and whether the two token sequences match.

## Files
- `app.py`: Gradio UI, streaming, timing, output comparison
- `backends.py`: model loading. **Plug in FlashVQ kernels in `load_flashvq()`**
- `requirements.txt`: packages for the server venv
- `start.sh` (laptop, WSL): copies the app to the server, starts `run.sh`, forwards the port
- `run.sh` (`i80i9node1`): creates `.venv` once, reinstalls only when `requirements.txt`
  changed, picks the first free GPU node, starts `app.py` there and forwards the port back

## Setup (done once, on the server)
```bash
.venv/bin/huggingface-cli login                # Llama-2 is gated; after the first start.sh
```
`transformers` must stay < 5 until the app is tested with 5.x.

## Run (from the laptop, in the Ubuntu terminal in this folder)
```bash
./start.sh                                                                  # Llama-2-7B, 4-bit NF4
./start.sh --model TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T --fp16
./start.sh --port 7861                                                      # if 7860 is taken; --port comes first
```
When the app prints `Running on local URL`, open http://localhost:7860. Ctrl+C stops it.
Port path: laptop -> `i80i9node1` -> GPU node, all `localhost:<port>`.

Manual run on a GPU node (no scripts): `.venv/bin/python app.py`, then forward the port
with `ssh -L 7860:<node>:7860 da0233@i80i9node1.in8.itec.kit.edu`.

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
