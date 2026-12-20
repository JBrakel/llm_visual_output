"""Side-by-side live token streaming: Baseline (left) vs FlashVQ (right).

    python app.py                      # Llama-2-7B, 4-bit, both panes
    python app.py --model <id> --fp16  # e.g. a small model in plain fp16
"""
import argparse
import queue
import threading
import time

import gradio as gr
from transformers.generation.streamers import BaseStreamer

import backends


class TokenStreamer(BaseStreamer):
    """Receives each new token id from model.generate() and timestamps it."""

    def __init__(self):
        self.queue = queue.Queue()
        self.skip_prompt = True  # generate() first calls put() with the prompt ids

    def put(self, value):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        self.queue.put((value.view(-1).tolist(), time.perf_counter()))

    def end(self):
        self.queue.put(None)


class Run:
    """One greedy generation running in a background thread."""

    def __init__(self, model, tok, prompt, max_new_tokens):
        self.ids, self.done, self.error = [], False, None
        self.t_start = self.t_first = self.t_last = None
        self.streamer = TokenStreamer()
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=tok.eos_token_id, streamer=self.streamer)
        self.thread = threading.Thread(target=self._generate, args=(model, kwargs), daemon=True)

    def _generate(self, model, kwargs):
        try:
            model.generate(**kwargs)
        except Exception as e:  # show errors in the UI instead of hanging
            self.error = repr(e)
            self.streamer.end()

    @property
    def started(self):
        return self.t_start is not None

    def start(self):
        self.t_start = time.perf_counter()
        self.thread.start()

    def poll(self):
        while True:
            try:
                item = self.streamer.queue.get_nowait()
            except queue.Empty:
                return
            if item is None:
                self.done = True
                return
            ids, t = item
            self.ids += ids
            self.t_first = self.t_first or t
            self.t_last = t

    def stats(self):
        if self.error:
            return f"**Error:** `{self.error}`"
        if not self.ids:
            return "running ..." if self.started else "waiting ..."
        ttft = (self.t_first - self.t_start) * 1e3
        n = len(self.ids)
        tps = (n - 1) / (self.t_last - self.t_first) if n > 1 else 0.0
        ms = 1e3 / tps if tps else 0.0
        return f"tokens: **{n}** | TTFT: **{ttft:.0f} ms** | decode: **{tps:.1f} tok/s** ({ms:.1f} ms/token)"


def compare(tok, a, b):
    for i, (x, y) in enumerate(zip(a.ids, b.ids)):
        if x != y:
            left, right = tok.convert_ids_to_tokens([x, y])
            return f"⚠️ Outputs diverge at token **{i}**: baseline `{left}` vs FlashVQ `{right}`"
    if len(a.ids) != len(b.ids):
        return f"⚠️ Identical for {min(len(a.ids), len(b.ids))} tokens, but lengths differ ({len(a.ids)} vs {len(b.ids)})"
    return f"✅ Identical token sequences ({len(a.ids)} tokens)"


def build_ui(tok, baseline, flashvq):
    def generate(prompt, max_new_tokens, sequential):
        left, right = (Run(m, tok, prompt, int(max_new_tokens)) for m in (baseline, flashvq))
        left.start()
        if not sequential:
            right.start()
        while True:
            left.poll()
            right.poll()
            if sequential and left.done and not right.started:
                right.start()
            done = left.done and right.done
            yield (tok.decode(left.ids, skip_special_tokens=True), left.stats(),
                   tok.decode(right.ids, skip_special_tokens=True), right.stats(),
                   compare(tok, left, right) if done else "")
            if done:
                return
            time.sleep(0.03)

    with gr.Blocks(title="Baseline vs FlashVQ") as demo:
        gr.Markdown("## Baseline vs FlashVQ: greedy decoding, side by side")
        prompt = gr.Textbox(label="Prompt", lines=3,
                            value="The key idea behind vector quantization of LLM weights is")
        with gr.Row():
            max_new = gr.Slider(16, 1024, value=256, step=16, label="Max new tokens")
            sequential = gr.Checkbox(value=False, label="One after another (clean timings; "
                                     "in parallel both share the GPU)")
            button = gr.Button("Generate", variant="primary")
        with gr.Row():
            with gr.Column():
                out_l = gr.Textbox(label="Baseline", lines=20, max_lines=20, autoscroll=True)
                stats_l = gr.Markdown()
            with gr.Column():
                out_r = gr.Textbox(label="FlashVQ", lines=20, max_lines=20, autoscroll=True)
                stats_r = gr.Markdown()
        verdict = gr.Markdown()
        button.click(generate, [prompt, max_new, sequential],
                     [out_l, stats_l, out_r, stats_r, verdict])
    return demo


def warmup(tok, model):
    """First call pays for CUDA init / JIT compilation; keep it out of the timings."""
    inputs = tok("Hello", return_tensors="pt").to(model.device)
    model.generate(**inputs, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=backends.MODEL_ID)
    parser.add_argument("--fp16", action="store_true", help="load in fp16 instead of 4-bit")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    tok = backends.load_tokenizer(args.model)
    baseline = backends.load_baseline(args.model, use_4bit=not args.fp16)
    flashvq = backends.load_flashvq(args.model, use_4bit=not args.fp16)
    for m in (baseline, flashvq):
        warmup(tok, m)
    build_ui(tok, baseline, flashvq).launch(server_port=args.port)
