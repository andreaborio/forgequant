#!/usr/bin/env python3
"""Build a benchmark-disjoint local calibration corpus for DS4 imatrix capture.

This intentionally avoids benchmark datasets. It samples local source/docs,
wraps snippets in practical engineering prompts, and renders them with
forge_corpus so `ds4 --imatrix-dataset` can consume the result.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import forge_corpus


HERE = Path(__file__).resolve().parent
DEFAULT_ROOTS = [
    Path("~/Beep/forgequant").expanduser(),
    Path("~/Beep/ds4").expanduser(),
]

EXTS = {
    ".c", ".h", ".m", ".mm", ".py", ".sh", ".md", ".json", ".toml", ".yaml", ".yml"
}

SKIP_DIRS = {
    ".git", ".github", "__pycache__", ".venv", "venv", "node_modules",
    "bench", "benchmarks", "evals", "results", "data", "_ab", "quarantine_overfit_20260618",
    "DeepSeek-V4-Flash-FP",
}

SKIP_NAME_PARTS = {
    "humaneval", "mbpp", "bigcodebench", "supergpqa", "mmlu", "benchmark", "benchy",
}

TEMPLATES = [
    "Review this local code or documentation excerpt. Identify the main behavior, likely failure modes, and one concrete test that would protect it.\n\n{snippet}",
    "Explain this excerpt as if you were preparing to modify it. Focus on data flow, assumptions, and edge cases.\n\n{snippet}",
    "Find one performance or memory-risk hypothesis in this excerpt, then propose a small experiment to verify it.\n\n{snippet}",
    "Given this local project excerpt, suggest the safest minimal change for maintainability without changing behavior.\n\n{snippet}",
]


def is_skipped(path):
    lowered = str(path).lower()
    return any(part in lowered for part in SKIP_NAME_PARTS)


def iter_files(roots):
    for root in roots:
        root = root.expanduser().resolve()
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".mypy")]
            base = Path(dirpath)
            if is_skipped(base):
                continue
            for name in filenames:
                path = base / name
                if path.suffix.lower() not in EXTS:
                    continue
                if is_skipped(path):
                    continue
                yield path


def read_text(path, max_bytes):
    try:
        raw = path.read_bytes()[:max_bytes]
    except OSError:
        return ""
    return raw.decode("utf-8", "ignore")


def chunks(text, max_chars):
    lines = [ln.rstrip() for ln in text.splitlines()]
    buf = []
    size = 0
    for line in lines:
        if not line and size > max_chars // 3:
            if buf:
                yield "\n".join(buf).strip()
            buf = []
            size = 0
            continue
        if size + len(line) + 1 > max_chars and buf:
            yield "\n".join(buf).strip()
            buf = []
            size = 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        out = "\n".join(buf).strip()
        if out:
            yield out


def lang_for(path):
    ext = path.suffix.lower().lstrip(".")
    return "text" if ext == "md" else ext


def sample_records(roots, max_prompts, max_file_bytes, chunk_chars):
    candidates = []
    for path in iter_files(roots):
        text = read_text(path, max_file_bytes)
        if len(text.strip()) < 200:
            continue
        for idx, chunk in enumerate(chunks(text, chunk_chars)):
            if len(chunk) < 200:
                continue
            rel = path
            for root in roots:
                try:
                    rel = path.relative_to(root.expanduser().resolve())
                    break
                except ValueError:
                    pass
            key = hashlib.sha1(f"{path}\0{idx}\0{chunk[:512]}".encode("utf-8", "ignore")).hexdigest()
            candidates.append((key, str(rel), path, idx, chunk))
    candidates.sort(key=lambda row: row[0])
    stride = max(1, len(candidates) // max(max_prompts, 1))
    picked = candidates[::stride][:max_prompts]
    records = []
    for n, (_key, rel, path, idx, chunk) in enumerate(picked):
        template = TEMPLATES[n % len(TEMPLATES)]
        snippet = f"File: {rel}\nChunk: {idx}\n\n```{lang_for(path)}\n{chunk}\n```"
        records.append({
            "id": hashlib.sha1(f"{rel}\0{idx}".encode()).hexdigest()[:12],
            "messages": [
                {"role": "system", "content": forge_corpus.DEFAULT_SYSTEM},
                {"role": "user", "content": template.format(snippet=snippet)},
            ],
            "source": str(path),
        })
    return records


def write_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="*", default=[str(p) for p in DEFAULT_ROOTS])
    ap.add_argument("--out-jsonl", default=str(Path("~/Beep/ds4-models/mixed_local_prompts.jsonl").expanduser()))
    ap.add_argument("--out-corpus", default=str(Path("~/Beep/ds4-models/mixed_local_corpus.txt").expanduser()))
    ap.add_argument("--max-prompts", type=int, default=240)
    ap.add_argument("--max-file-bytes", type=int, default=120_000)
    ap.add_argument("--chunk-chars", type=int, default=3600)
    ap.add_argument("--mode", choices=("both", "think", "nothink"), default="both")
    args = ap.parse_args(argv)

    roots = [Path(p) for p in args.roots]
    records = sample_records(roots, args.max_prompts, args.max_file_bytes, args.chunk_chars)
    if not records:
        raise SystemExit("no local records found")

    out_jsonl = Path(args.out_jsonl).expanduser()
    out_corpus = Path(args.out_corpus).expanduser()
    write_jsonl(records, out_jsonl)
    modes = ("nothink", "think") if args.mode == "both" else (args.mode,)
    n, size = forge_corpus.build_corpus(str(out_jsonl), str(out_corpus), modes=modes, category="mixed_local")

    meta = {
        "records": len(records),
        "rendered_prompts": n,
        "bytes": size,
        "roots": [str(p.expanduser().resolve()) for p in roots],
        "jsonl": str(out_jsonl),
        "corpus": str(out_corpus),
        "note": "benchmark-disjoint local source/docs corpus; not a task benchmark",
    }
    with open(str(out_corpus) + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
