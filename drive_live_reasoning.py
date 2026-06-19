#!/usr/bin/env python3
"""Drive benchmark-disjoint local prompts through ds4-server in thinking mode.

The driver intentionally writes only metadata and timing, not prompt or response
content. The server-side imatrix already stores aggregate activation statistics
only.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_records(path, limit, stride):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if stride > 1:
        rows = rows[::stride]
    return rows[:limit]


def post_json(url, body, timeout):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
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
    raise SystemExit(f"server not ready after {timeout}s: {last}")


def choice_text_len(resp):
    try:
        content = resp["choices"][0]["message"].get("content") or ""
        reasoning = resp["choices"][0]["message"].get("reasoning_content") or ""
        return len(content), len(reasoning)
    except Exception:
        return 0, 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("--source", default=str(Path("~/Beep/ds4-models/mixed_local_prompts.jsonl").expanduser()))
    ap.add_argument("--out", default=str(Path("~/Beep/ds4-models/mixed_local_live_reasoning_drive.jsonl").expanduser()))
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--stride", type=int, default=7,
                    help="deterministic spread through the local prompt pool")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--ready-timeout", type=int, default=600)
    args = ap.parse_args(argv)

    base = args.url.rstrip("/")
    wait_ready(base, args.ready_timeout)
    records = load_records(Path(args.source).expanduser(), args.limit, args.stride)
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"driving {len(records)} local reasoning prompts -> {base}", flush=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for i, rec in enumerate(records, 1):
            messages = rec.get("messages") or []
            body = {
                "model": "deepseek-reasoner",
                "messages": messages,
                "max_tokens": args.max_tokens,
                "temperature": 0.0
            }
            t0 = time.time()
            row = {
                "i": i,
                "id": rec.get("id"),
                "source": rec.get("source"),
                "max_tokens": args.max_tokens,
                "ok": False,
            }
            try:
                resp = post_json(base + "/v1/chat/completions", body, args.timeout)
                content_len, reasoning_len = choice_text_len(resp)
                row.update({
                    "ok": True,
                    "elapsed_s": round(time.time() - t0, 3),
                    "content_chars": content_len,
                    "reasoning_chars": reasoning_len,
                    "usage": resp.get("usage", {}),
                })
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                row.update({"elapsed_s": round(time.time() - t0, 3), "error": str(exc)})
            out.write(json.dumps(row) + "\n")
            out.flush()
            status = "ok" if row["ok"] else "ERR"
            toks = row.get("usage", {}).get("completion_tokens", "?")
            print(f"  [{i}/{len(records)}] {status} {row['elapsed_s']}s completion_tokens={toks}", flush=True)

    print(f"drive log -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
