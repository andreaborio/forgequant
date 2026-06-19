#!/usr/bin/env python3
"""Measure DS4 local decode speed for ForgeQuant frontier GGUFs.

The runner starts ds4-server for each model, sends the same deterministic prompt
set, and records timing plus usage metadata. It intentionally does not store
prompt text or model responses.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def existing_path(*parts):
    for root in (Path("~/Beep").expanduser(), Path("~/BEEP").expanduser()):
        p = root.joinpath(*parts)
        if p.exists():
            return p
    return Path("~/Beep").expanduser().joinpath(*parts)


DS4_DIR = Path(os.environ.get("DS4_DIR") or existing_path("ds4")).expanduser()
MODELS_DIR = Path(os.environ.get("MODELS_DIR") or existing_path("ds4-models")).expanduser()
DS4_SERVER = DS4_DIR / "ds4-server"
OUT_DIR = MODELS_DIR / "_frontier"

DEFAULT_MODELS = {
    "plain2bit": MODELS_DIR / "DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf",
    "mixed-local-iq2": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-iq2.gguf",
    "mixed-local-min2": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-min2.gguf",
    "mixed-local-q4knee4": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-q4knee4.gguf",
    "mixed-local-stream6": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-stream6.gguf",
    "mixed-local-hot6": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-hot6.gguf",
}

SYNTHETIC_PROMPTS = [
    "In one paragraph, explain the tradeoff between imatrix calibration and runtime MoE routing stability.",
    "Write a concise checklist for debugging a local quantized LLM that is slower than expected.",
    "Given a 2-bit MoE model and a small Q4 budget, describe how you would choose which layers to upcast.",
    "Summarize why benchmark leakage can make a quantization recipe look better than it really is.",
    "Propose a small A/B experiment for measuring quality per gigabyte in a local inference setup.",
    "Explain the difference between prompt-side activation capture and live decode activation capture.",
]


def die(msg):
    raise SystemExit("frontier_speed: " + msg)


def parse_model_arg(text):
    if "=" not in text:
        die(f"--model expects tag=/path/model.gguf, got {text!r}")
    tag, path = text.split("=", 1)
    return tag.strip(), Path(path).expanduser()


def load_prompt_records(path, limit, stride):
    if not path:
        return [{"id": f"synthetic-{i}", "messages": [{"role": "user", "content": p}]}
                for i, p in enumerate(SYNTHETIC_PROMPTS[:limit], 1)]
    rows = []
    with open(Path(path).expanduser(), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if stride > 1:
        rows = rows[::stride]
    out = []
    for i, rec in enumerate(rows[:limit], 1):
        out.append({
            "id": rec.get("id") or f"prompt-{i}",
            "source": rec.get("source"),
            "messages": rec.get("messages") or [{"role": "user", "content": rec.get("prompt", "")}],
        })
    return out


def post_json(url, body, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def wait_ready(base_url, timeout):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=5) as resp:
                resp.read()
                return
        except Exception as exc:
            last = exc
            time.sleep(2)
    die(f"server not ready after {timeout}s: {last}")


def start_server(gguf, port, ctx, cache):
    cmd = [
        str(DS4_SERVER), "-m", str(gguf), "--port", str(port), "-c", str(ctx),
        "--ssd-streaming", "--ssd-streaming-cache-experts", str(cache),
    ]
    print("$ " + " ".join(cmd), flush=True)
    log_path = OUT_DIR / f"speed_server_{int(time.time())}.log"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(DS4_DIR), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    return proc, log, log_path


def stop_server(proc, log):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    log.close()


def run_one(tag, gguf, prompts, args, mode):
    base = f"http://127.0.0.1:{args.port}"
    proc, log, log_path = start_server(gguf, args.port, args.ctx, args.cache)
    rows = []
    try:
        wait_ready(base, args.ready_timeout)
        warm = {
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "think": False,
        }
        post_json(base + "/v1/chat/completions", warm, args.timeout)
        for i, rec in enumerate(prompts, 1):
            thinking = mode == "think"
            body = {
                "model": "deepseek-reasoner" if thinking else "deepseek-v4-flash",
                "messages": rec["messages"],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            }
            if not thinking:
                body["think"] = False
            t0 = time.time()
            row = {
                "tag": tag,
                "mode": mode,
                "i": i,
                "id": rec.get("id"),
                "source": rec.get("source"),
                "ok": False,
            }
            try:
                resp = post_json(base + "/v1/chat/completions", body, args.timeout)
                elapsed = time.time() - t0
                usage = resp.get("usage") or {}
                completion = int(usage.get("completion_tokens") or 0)
                row.update({
                    "ok": True,
                    "elapsed_s": round(elapsed, 3),
                    "completion_tokens": completion,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "tok_s": round(completion / elapsed, 4) if elapsed > 0 and completion else 0.0,
                })
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                row.update({"elapsed_s": round(time.time() - t0, 3), "error": str(exc)})
            rows.append(row)
            status = "ok" if row["ok"] else "ERR"
            print(f"  [{tag} {mode} {i}/{len(prompts)}] {status} "
                  f"{row.get('completion_tokens', 0)} tok {row.get('elapsed_s')}s "
                  f"{row.get('tok_s', 0.0)} tok/s", flush=True)
    finally:
        stop_server(proc, log)
    return rows, str(log_path)


def summarize(rows, models):
    out = []
    groups = {}
    for row in rows:
        if row.get("ok"):
            groups.setdefault((row["tag"], row["mode"]), []).append(row)
    for (tag, mode), rs in sorted(groups.items()):
        toks = sum(r["completion_tokens"] for r in rs)
        elapsed = sum(r["elapsed_s"] for r in rs)
        size_gb = models[tag].stat().st_size / 1e9
        tok_s = toks / elapsed if elapsed > 0 else 0.0
        out.append({
            "tag": tag,
            "mode": mode,
            "n": len(rs),
            "completion_tokens": toks,
            "elapsed_s": round(elapsed, 3),
            "tok_s": round(tok_s, 4),
            "size_gb": round(size_gb, 3),
            "tok_s_per_gb": round(tok_s / size_gb, 6) if size_gb else 0.0,
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[],
                    help="tag=/path/model.gguf. Defaults to existing frontier models.")
    ap.add_argument("--prompt-jsonl", default="")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--stride", type=int, default=11)
    ap.add_argument("--modes", nargs="+", choices=("nothink", "think"), default=["nothink"])
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--cache", default="30GB")
    ap.add_argument("--port", type=int, default=8027)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--ready-timeout", type=int, default=600)
    ap.add_argument("--out", default=str(OUT_DIR / "speed_runs.jsonl"))
    args = ap.parse_args(argv)

    if not DS4_SERVER.exists():
        die(f"missing ds4-server: {DS4_SERVER}")

    models = dict(parse_model_arg(x) for x in args.model) if args.model else DEFAULT_MODELS
    models = {tag: path for tag, path in models.items() if path.exists()}
    if not models:
        die("no existing models to test")

    prompts = load_prompt_records(args.prompt_jsonl, args.limit, args.stride)
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []
    logs = {}
    for tag, gguf in models.items():
        for mode in args.modes:
            rows, log_path = run_one(tag, gguf, prompts, args, mode)
            logs[f"{tag}:{mode}"] = log_path
            all_rows.extend(rows)
            with open(out_path, "a", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")

    summary = summarize(all_rows, models)
    print()
    print("tag                   mode       n   tok/s   sizeGB   tok/s/GB")
    for row in summary:
        print(f"{row['tag']:<21} {row['mode']:<8} {row['n']:>2}"
              f" {row['tok_s']:>7.3f} {row['size_gb']:>8.2f} {row['tok_s_per_gb']:>10.5f}")
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"runs -> {out_path}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
