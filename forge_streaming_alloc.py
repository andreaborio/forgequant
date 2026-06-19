#!/usr/bin/env python3
"""Offline streaming-aware allocation planner for ForgeQuant/DS4.

The script is read-only. It combines:

- imatrix layer energy/sensitivity from coder.dat;
- expert-profile cache hit rates from DS4 profiling;
- official-continuation score TSVs from ab_quality.py;
- ForgeQuant recipes.

It estimates which layer boosts are worth testing when the objective is not
"best quality at any size", but "quality per extra byte streamed on the miss
path".
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import forge_imatrix  # noqa: E402


ARMS = {
    "q2": "coder-iq2",
    "last6": "coder-last6",
    "hot1": "coder-q4boost1",
    "hot2": "coder-q4boost2",
    "hot3": "coder-q4boost3",
    "hot4": "coder-q4boost4",
    "hot6": "coder-q4boost",
    "hot12": "coder-q4boost12",
    "contrast6": "coder-contrast",
    "sens6": "coder-q4boost-sens",
    "v2": "coder-q4boost-v2",
}

DEFAULT_KS = (1, 2, 3, 4, 6, 8, 12)


def existing_path(*parts):
    for root in (Path("~/Beep").expanduser(), Path("~/BEEP").expanduser()):
        p = root.joinpath(*parts)
        if p.exists():
            return p
    return Path("~/Beep").expanduser().joinpath(*parts)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def read_scores(ab_dir):
    rows = {}
    if not ab_dir.exists():
        return rows
    for path in sorted(ab_dir.glob("score_*.tsv")):
        tag = path.stem.replace("score_", "", 1)
        vals = []
        first = []
        lcp = []
        targets = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if not row:
                    continue
                vals.append(float(row["avg_nll"]))
                first.append(int(row["first_match"]))
                lcp.append(int(row["greedy_lcp"]))
                targets.append(int(row["target_tokens"]))
        if not vals:
            continue
        full = [1 if a >= b else 0 for a, b in zip(lcp, targets)]
        rows[tag] = {
            "n": len(vals),
            "avg_nll": statistics.fmean(vals),
            "first_match_pct": 100.0 * statistics.fmean(first),
            "avg_lcp": statistics.fmean(lcp),
            "full_lcp_pct": 100.0 * statistics.fmean(full),
            "path": str(path),
        }
    return rows


def parse_layers_expr(expr, stats, general_stats=None, mode="energy"):
    if expr is None:
        return []
    if isinstance(expr, list):
        return sorted(int(x) for x in expr)
    if isinstance(expr, int):
        return [expr]
    if not isinstance(expr, str):
        raise ValueError(f"unsupported boost layers expression: {expr!r}")

    text = expr.strip().lower()
    if text.startswith("auto:"):
        n = int(text.split(":", 1)[1])
        if mode == "sensitivity":
            return sorted(stats.get("sens_layers", [])[:n])
        if mode == "contrast":
            if general_stats is None:
                raise ValueError("contrast mode needs a baseline imatrix")
            rows = forge_imatrix.contrast_cached(stats, general_stats)
            return sorted(r["layer"] for r in rows[:n])
        return sorted(stats.get("hot_layers", [])[:n])

    out = []
    for part in text.replace(",", " ").split():
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def load_recipes(recipe_dir, stats, general_stats):
    out = {}
    for path in sorted(recipe_dir.glob("*.json")):
        rec = load_json(path)
        name = rec.get("name") or path.stem
        boost = rec.get("boost") or {}
        mode = boost.get("mode", "energy")
        layers = parse_layers_expr(boost.get("layers"), stats, general_stats, mode=mode)
        out[name] = {
            "path": str(path),
            "recipe": rec,
            "layers": layers,
            "boost_type": boost.get("type", "q4_k") if layers else None,
        }
    return out


def bpw(qtype):
    try:
        return forge_imatrix.BPW[qtype]
    except KeyError as exc:
        raise ValueError(f"unknown quant type: {qtype}") from exc


def family_dims(stats):
    fam = stats["families"]
    n_embd = fam.get("w1") or fam.get("w3")
    n_ff = fam.get("w2")
    if not n_embd or not n_ff:
        raise ValueError(f"cannot infer family dimensions from {fam}")
    return int(n_embd), int(n_ff)


def bytes_per_expert(stats, quant):
    n_embd, n_ff = family_dims(stats)
    params = n_embd * n_ff
    q_w1 = quant.get("routed_w1", "iq2_xxs")
    q_w2 = quant.get("routed_w2", "q2_k")
    q_w3 = quant.get("routed_w3", "iq2_xxs")
    return params * (bpw(q_w1) + bpw(q_w2) + bpw(q_w3)) / 8.0


def bytes_per_boosted_expert(stats, boost_type):
    n_embd, n_ff = family_dims(stats)
    params = n_embd * n_ff
    return params * 3.0 * bpw(boost_type) / 8.0


def model_delta_bytes(stats, recipe_info):
    layers = recipe_info["layers"]
    if not layers:
        return 0.0
    rec = recipe_info["recipe"]
    quant = rec.get("quant") or {}
    boost_type = recipe_info.get("boost_type") or "q4_k"
    per_expert_delta = bytes_per_boosted_expert(stats, boost_type) - bytes_per_expert(stats, quant)
    return len(layers) * stats["n_experts"] * per_expert_delta


def output_gguf(models_dir, recipe_name, rec):
    out = rec.get("out")
    if out:
        text = out.replace("{models}", str(models_dir)).replace("{name}", recipe_name)
        return Path(os.path.expanduser(text))
    return models_dir / f"DeepSeek-V4-Flash-{recipe_name}.gguf"


def cache_hit_for(layer_row, cache_n):
    cache = layer_row.get("cache", [])
    if not cache:
        return 0.0
    exact = [c for c in cache if int(c["n"]) == cache_n]
    if exact:
        return float(exact[0].get("weighted_hit_rate", exact[0].get("hit_rate", 0.0)))
    by_distance = sorted(cache, key=lambda c: abs(int(c["n"]) - cache_n))
    return float(by_distance[0].get("weighted_hit_rate", by_distance[0].get("hit_rate", 0.0)))


def layer_streaming_rows(stats, profile, cache_n, quant, boost_type):
    by_layer = {int(r["layer"]): r for r in profile.get("layers_detail", [])}
    per_base = bytes_per_expert(stats, quant)
    per_boost = bytes_per_boosted_expert(stats, boost_type)
    per_extra = per_boost - per_base
    experts_used = int(profile.get("expert_used", 6))
    rows = []
    for layer in stats["layers"]:
        lid = int(layer["layer"])
        prof = by_layer.get(lid, {})
        hit = cache_hit_for(prof, cache_n)
        miss = max(0.0, 1.0 - hit)
        extra_miss = experts_used * miss * per_extra
        energy = float(layer.get("share", 0.0))
        sens = float(layer.get("sens_share", 0.0))
        rows.append({
            "layer": lid,
            "energy_share": energy,
            "sens_share": sens,
            "weighted_hit": hit,
            "weighted_miss": miss,
            "extra_miss_bytes_per_token": extra_miss,
            "energy_eff": energy / extra_miss if extra_miss > 0 else math.inf,
            "sens_eff": sens / extra_miss if extra_miss > 0 else math.inf,
            "unique_experts": int(prof.get("unique_experts", 0) or 0),
            "hash_router": bool(prof.get("hash_router", False)),
        })
    return rows


def sum_extra_miss(layer_rows, layers):
    wanted = set(layers)
    return sum(r["extra_miss_bytes_per_token"] for r in layer_rows if r["layer"] in wanted)


def summarize_observed(recipes, scores, stats, models_dir, layer_rows):
    base_size = None
    base_info = recipes.get("coder-iq2")
    if base_info:
        base_path = output_gguf(models_dir, "coder-iq2", base_info["recipe"])
        if base_path.exists():
            base_size = base_path.stat().st_size
    base_score = scores.get("q2", {}).get("avg_nll")

    rows = []
    for tag, name in ARMS.items():
        info = recipes.get(name)
        if not info:
            continue
        rec = info["recipe"]
        path = output_gguf(models_dir, name, rec)
        estimated_delta = model_delta_bytes(stats, info)
        actual_size = path.stat().st_size if path.exists() else None
        size = actual_size if actual_size is not None else ((base_size or 0) + estimated_delta)
        score = scores.get(tag)
        avg_nll = score.get("avg_nll") if score else None
        nll_delta = (avg_nll - base_score) if avg_nll is not None and base_score is not None else None
        rows.append({
            "tag": tag,
            "recipe": name,
            "layers": info["layers"],
            "n_layers": len(info["layers"]),
            "size_gb": size / 1e9 if size else None,
            "estimated_delta_gb": estimated_delta / 1e9,
            "extra_miss_mb_per_token": sum_extra_miss(layer_rows, info["layers"]) / 1e6,
            "avg_nll": avg_nll,
            "nll_delta_vs_q2": nll_delta,
            "score_n": score.get("n") if score else None,
            "gguf_exists": actual_size is not None,
        })
    return rows


def pick(rows, key, k):
    return sorted((r for r in rows if not r["hash_router"]), key=lambda r: r[key], reverse=True)[:k]


def candidate_sets(layer_rows, ks):
    out = []
    for k in ks:
        specs = [
            ("stream-energy", "energy_eff"),
            ("stream-sens", "sens_eff"),
            ("raw-energy", "energy_share"),
            ("raw-sens", "sens_share"),
        ]
        for name, key in specs:
            layers = sorted(r["layer"] for r in pick(layer_rows, key, k))
            out.append({
                "name": f"{name}{k}",
                "k": k,
                "ranker": key,
                "layers": layers,
                "energy_mass": sum(r["energy_share"] for r in layer_rows if r["layer"] in layers),
                "sens_mass": sum(r["sens_share"] for r in layer_rows if r["layer"] in layers),
                "extra_miss_mb_per_token": sum_extra_miss(layer_rows, layers) / 1e6,
            })
    seen = set()
    uniq = []
    for row in out:
        key = tuple(row["layers"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(row)
    return uniq


def pareto(rows):
    """Return rows not dominated by higher sens mass and lower/equal miss cost."""
    keep = []
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            better_or_equal_quality = other["sens_mass"] >= row["sens_mass"]
            better_or_equal_cost = other["extra_miss_mb_per_token"] <= row["extra_miss_mb_per_token"]
            strictly_better = (
                other["sens_mass"] > row["sens_mass"]
                or other["extra_miss_mb_per_token"] < row["extra_miss_mb_per_token"]
            )
            if better_or_equal_quality and better_or_equal_cost and strictly_better:
                dominated = True
                break
        if not dominated:
            keep.append(row)
    return sorted(keep, key=lambda r: (-r["sens_mass"], r["extra_miss_mb_per_token"]))


def fmt_layers(layers):
    return "[" + ",".join(str(x) for x in layers) + "]"


def print_report(data):
    print("== ForgeQuant streaming-aware allocation planner ==")
    print(f"models_dir: {data['models_dir']}")
    print(f"cache_n: {data['cache_n']}")
    print(f"base bytes/expert: {data['base_bytes_per_expert'] / 1e6:.2f} MB")
    print(f"q4 bytes/expert:   {data['q4_bytes_per_expert'] / 1e6:.2f} MB")
    print()

    print("== observed recipes ==")
    print("tag          k  sizeGB  dGB    missMB/tok  avgNLL   dNLL     layers")
    for r in data["observed"]:
        avg = "NA" if r["avg_nll"] is None else f"{r['avg_nll']:.6f}"
        d = "NA" if r["nll_delta_vs_q2"] is None else f"{r['nll_delta_vs_q2']:+.6f}"
        size = "NA" if r["size_gb"] is None else f"{r['size_gb']:.2f}"
        print(f"{r['tag']:<12} {r['n_layers']:>2} {size:>6} {r['estimated_delta_gb']:>5.2f}"
              f" {r['extra_miss_mb_per_token']:>10.2f} {avg:>8} {d:>8}  {fmt_layers(r['layers'])}")
    print()

    print("== top layers by streaming efficiency ==")
    print("layer  energy%  sens%  hit%   missMB/tok  energyEff  sensEff")
    for r in sorted(data["layers"], key=lambda x: x["sens_eff"], reverse=True)[:14]:
        print(f"{r['layer']:>5} {100*r['energy_share']:>8.2f} {100*r['sens_share']:>6.2f}"
              f" {100*r['weighted_hit']:>5.1f} {r['extra_miss_bytes_per_token']/1e6:>10.2f}"
              f" {r['energy_eff']*1e9:>10.3f} {r['sens_eff']*1e9:>8.3f}")
    print()

    print("== candidate Pareto front (sens mass vs miss cost) ==")
    print("name             k  sens%  energy%  missMB/tok  layers")
    for r in data["pareto"]:
        print(f"{r['name']:<16} {r['k']:>2} {100*r['sens_mass']:>6.2f}"
              f" {100*r['energy_mass']:>8.2f} {r['extra_miss_mb_per_token']:>10.2f}"
              f"  {fmt_layers(r['layers'])}")


def build_data(args):
    models_dir = Path(args.models_dir).expanduser()
    ab_dir = Path(args.ab_dir).expanduser()
    profile_path = Path(args.profile).expanduser()
    coder_dat = Path(args.imatrix).expanduser()
    general_dat = Path(args.general_imatrix).expanduser() if args.general_imatrix else None
    if coder_dat.name == "coder.dat" and not args.allow_overfit_coder_dat:
        raise SystemExit(
            "refusing benchmark-derived coder.dat by default; it is quarantined/overfit. "
            "Use --imatrix with a mixed/held-out/live-neutral imatrix, or pass "
            "--allow-overfit-coder-dat for historical reproduction only."
        )

    stats = forge_imatrix.cached_stats(str(coder_dat), n_experts=args.experts)
    general_stats = None
    if general_dat and general_dat.exists():
        general_stats = forge_imatrix.cached_stats(str(general_dat), n_experts=args.experts)
    profile = load_json(profile_path)
    scores = read_scores(ab_dir)
    recipes = load_recipes(HERE / "recipes", stats, general_stats)

    base_quant = recipes.get("coder-iq2", {}).get("recipe", {}).get("quant", {
        "routed_w1": "iq2_xxs",
        "routed_w2": "q2_k",
        "routed_w3": "iq2_xxs",
    })
    layer_rows = layer_streaming_rows(stats, profile, args.cache_n, base_quant, args.boost_type)
    observed = summarize_observed(recipes, scores, stats, models_dir, layer_rows)
    candidates = candidate_sets(layer_rows, args.ks)
    fronts = pareto(candidates)
    return {
        "models_dir": str(models_dir),
        "ab_dir": str(ab_dir),
        "profile": str(profile_path),
        "imatrix": str(coder_dat),
        "cache_n": args.cache_n,
        "boost_type": args.boost_type,
        "base_bytes_per_expert": bytes_per_expert(stats, base_quant),
        "q4_bytes_per_expert": bytes_per_boosted_expert(stats, args.boost_type),
        "observed": observed,
        "layers": sorted(layer_rows, key=lambda r: r["layer"]),
        "candidates": candidates,
        "pareto": fronts,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", default=str(existing_path("ds4-models")))
    ap.add_argument("--ab-dir", default=str(existing_path("ds4-models", "_ab")))
    ap.add_argument("--profile", default=str(existing_path("expert_profile", "coding_flash.json")))
    ap.add_argument("--imatrix", default=str(existing_path("ds4-models", "mixed_local_prompt.dat")))
    ap.add_argument("--general-imatrix", default=str(existing_path("ds4-models", "general.dat")))
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--cache-n", type=int, default=32,
                    help="expert-cache residency proxy to read from the DS4 profile")
    ap.add_argument("--boost-type", default="q4_k")
    ap.add_argument("--ks", type=int, nargs="*", default=list(DEFAULT_KS))
    ap.add_argument("--allow-overfit-coder-dat", action="store_true",
                    help="historical reproduction only: allow benchmark-derived coder.dat")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    data = build_data(args)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print_report(data)


if __name__ == "__main__":
    main()
