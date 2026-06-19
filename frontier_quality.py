#!/usr/bin/env python3
"""Score ForgeQuant frontier GGUFs against official DeepSeek continuations.

This is a lightweight quality gate, not a benchmark claim. It uses ds4's
quality-testing scorer to compute teacher-forced NLL against official
DeepSeek-V4-Flash continuations, plus first-token and greedy-LCP agreement.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def existing_path(*parts):
    for root in (Path("~/Beep").expanduser(), Path("~/BEEP").expanduser()):
        p = root.joinpath(*parts)
        if p.exists():
            return p
    return Path("~/Beep").expanduser().joinpath(*parts)


DS4_DIR = Path(os.environ.get("DS4_DIR") or existing_path("ds4")).expanduser()
MODELS_DIR = Path(os.environ.get("MODELS_DIR") or existing_path("ds4-models")).expanduser()
QUALDIR = DS4_DIR / "gguf-tools" / "quality-testing"
SCORER = QUALDIR / "score_official"
COMPARE = QUALDIR / "compare_scores.py"
MANIFEST = QUALDIR / "data" / "flash" / "manifest.tsv"
OUT_DIR = MODELS_DIR / "_frontier"


DEFAULT_MODELS = {
    "plain2bit": MODELS_DIR / "DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf",
    "mixed-local-iq2": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-iq2.gguf",
    "mixed-local-min2": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-min2.gguf",
    "mixed-local-q4knee4": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-q4knee4.gguf",
    "mixed-local-stream6": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-stream6.gguf",
    "mixed-local-hot6": MODELS_DIR / "DeepSeek-V4-Flash-mixed-local-hot6.gguf",
}


def die(msg):
    raise SystemExit("frontier_quality: " + msg)


def parse_model_arg(text):
    if "=" not in text:
        die(f"--model expects tag=/path/model.gguf, got {text!r}")
    tag, path = text.split("=", 1)
    tag = tag.strip()
    if not tag:
        die("--model tag cannot be empty")
    return tag, Path(path).expanduser()


def load_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    cases = len(rows)
    toks = sum(int(r["target_tokens"]) for r in rows)
    nll = sum(float(r["nll"]) for r in rows)
    first = sum(int(r["first_match"]) for r in rows)
    lcp = sum(int(r["greedy_lcp"]) for r in rows)
    full = sum(1 for r in rows if int(r["greedy_lcp"]) >= int(r["target_tokens"]))
    return {
        "cases": cases,
        "tokens": toks,
        "avg_nll": nll / toks if toks else 0.0,
        "first_match_pct": 100.0 * first / cases if cases else 0.0,
        "avg_lcp": lcp / cases if cases else 0.0,
        "full_lcp_pct": 100.0 * full / cases if cases else 0.0,
    }


def score_model(tag, gguf, ctx, force):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tsv = OUT_DIR / f"score_{tag}.tsv"
    if force or not tsv.exists():
        cmd = [str(SCORER), str(gguf), str(MANIFEST), str(tsv), str(ctx)]
        print("$ " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=str(DS4_DIR)).returncode
        if rc != 0:
            die(f"scorer failed for {tag} with rc={rc}")
    stats = load_tsv(tsv)
    stats.update({
        "tag": tag,
        "gguf": str(gguf),
        "tsv": str(tsv),
        "size_gb": gguf.stat().st_size / 1e9,
    })
    return stats


def print_table(rows):
    if not rows:
        print("no scored models")
        return
    base = rows[0]
    print()
    print("tag                   sizeGB   avgNLL    dNLL     first%   LCP   full%")
    for r in rows:
        d = r["avg_nll"] - base["avg_nll"]
        print(f"{r['tag']:<21} {r['size_gb']:>6.2f}  {r['avg_nll']:>7.5f}"
              f" {d:>+8.5f}  {r['first_match_pct']:>6.1f}"
              f" {r['avg_lcp']:>6.2f} {r['full_lcp_pct']:>6.1f}")
    print()
    print("lower avgNLL is better; dNLL is relative to the first scored model.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[],
                    help="tag=/path/model.gguf. Defaults to existing frontier models.")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--force", action="store_true", help="rescore even when TSV exists")
    ap.add_argument("--json-out", default=str(OUT_DIR / "quality_summary.json"))
    ap.add_argument("--compare", action="store_true",
                    help="run compare_scores.py for first model vs every other model")
    args = ap.parse_args(argv)

    if not SCORER.exists():
        die(f"missing scorer: {SCORER}")
    if not MANIFEST.exists():
        die(f"missing official manifest: {MANIFEST}")

    models = dict(parse_model_arg(x) for x in args.model) if args.model else DEFAULT_MODELS
    rows = []
    skipped = []
    for tag, gguf in models.items():
        if not gguf.exists():
            skipped.append((tag, str(gguf)))
            continue
        rows.append(score_model(tag, gguf, args.ctx, args.force))

    print_table(rows)
    out = Path(args.json_out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "skipped": skipped}, f, indent=2)
    print(f"summary -> {out}")
    if skipped:
        print("skipped missing models:")
        for tag, path in skipped:
            print(f"  {tag}: {path}")

    if args.compare and len(rows) > 1 and COMPARE.exists():
        base = rows[0]
        for row in rows[1:]:
            print(f"\n== compare {base['tag']} vs {row['tag']} ==")
            subprocess.run([sys.executable, str(COMPARE), base["tsv"], row["tsv"]])


if __name__ == "__main__":
    main()
