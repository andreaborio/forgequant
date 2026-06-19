#!/usr/bin/env python3
"""Drive coding traffic through a ds4-server running with DS4_EXPERT_PROFILE, then
(parse mode) summarize the routed-expert concentration / cache-hit curve it wrote.

Usage:
  expert_profile_drive.py drive  <server_url> <n_total>   # POST coding prompts, discard output
  expert_profile_drive.py drive-jsonl <server_url> <jsonl> <n_total> [max_tokens]
  expert_profile_drive.py parse  <profile.json>           # summarize concentration
  expert_profile_drive.py compare <old_profile.json> <new_profile.json>
  expert_profile_drive.py make-mask <profile.json> <keep_k> <out_mask.txt> [weight|count]
  expert_profile_drive.py make-global-mask <profile.json> <keep_k_equiv> <out_mask.txt> [weight|count] [min_keep]
  expert_profile_drive.py make-coverage-mask <profile.json> <coverage_pct> <out_mask.txt> [min_keep] [max_keep]
  expert_profile_drive.py make-hotlist <profile.json> <out_hotlist.txt> [limit] [balanced|global] [count|weight] [routed-only|all]

The point: coder.dat (the imatrix) is COUNT-NORMALIZED so it measures intensity-when-routed,
not routing frequency, and reports near-uniform expert energy. The --expert-profile JSON
records hist (routing counts) + weight_hist (router gate mass) + an LRU cache simulation at
caps 1..384 — the right signal for 'how many experts does coding actually need resident'.
"""
import json, sys, urllib.request, time, os, math

DATA = os.path.expanduser("~/Beep/benchy-dash/data")
# representative coding mix (same prompt wrapper as eval_code.py), ~1h on Flash q2 streaming
MIX = [("bigcodebench", 40), ("bigcodebench_ext", 80), ("lcb_v6_func", 40), ("mbppplus", 20)]
WRAP = ("Complete the following Python task. Respond with ONLY the function "
        "implementation inside a single ```python code block — no prose, no examples.\n\n")


def load_prompts(n_total):
    out = []
    for bench, n in MIX:
        rows = [json.loads(l) for l in open(f"{DATA}/{bench}.jsonl") if l.strip()][:n]
        for r in rows:
            out.append((bench, WRAP + r["prompt"]))
    return out[:n_total] if n_total else out


def drive(url, n_total):
    prompts = load_prompts(n_total)
    print(f"driving {len(prompts)} coding prompts -> {url}", flush=True)
    t0 = time.time()
    for i, (bench, prompt) in enumerate(prompts, 1):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                           "max_tokens": 1536, "temperature": 0.0, "think": False}).encode()
        req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                json.loads(resp.read())  # discard; we only want the routing it drove
        except Exception as e:
            print(f"  [{i}/{len(prompts)}] {bench} ERROR {e}", flush=True)
            continue
        if i % 10 == 0 or i == len(prompts):
            dt = time.time() - t0
            print(f"  [{i}/{len(prompts)}] {bench}  {dt:.0f}s  {dt/i:.1f}s/task", flush=True)
    print(f"drive done in {time.time()-t0:.0f}s", flush=True)


def load_jsonl_prompts(path, n_total):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not messages:
                prompt = row.get("prompt") or row.get("text") or row.get("content")
                if not prompt:
                    continue
                messages = [{"role": "user", "content": prompt}]
            rows.append((row.get("id") or f"row_{len(rows):04d}", messages))
            if n_total and len(rows) >= n_total:
                break
    return rows


def post_chat(url, messages, max_tokens):
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "think": False,
    }).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def drive_jsonl(url, path, n_total, max_tokens):
    prompts = load_jsonl_prompts(path, n_total)
    print(f"driving {len(prompts)} jsonl prompts -> {url} max_tokens={max_tokens}", flush=True)
    t0 = time.time()
    ok = 0
    for i, (pid, messages) in enumerate(prompts, 1):
        try:
            post_chat(url, messages, max_tokens)
            ok += 1
        except Exception as e:
            print(f"  [{i}/{len(prompts)}] {pid} ERROR {e}", flush=True)
            continue
        if i % 10 == 0 or i == len(prompts):
            dt = time.time() - t0
            print(f"  [{i}/{len(prompts)}] ok={ok}  {dt:.0f}s  {dt/max(i,1):.1f}s/prompt", flush=True)
    print(f"drive-jsonl done ok={ok}/{len(prompts)} in {time.time()-t0:.0f}s", flush=True)


def topk_weight_cutoffs(layer, cutoffs=(50.0, 80.0, 90.0, 95.0, 99.0)):
    experts = layer.get("top_experts", [])
    total = sum(float(e.get("weight", 0.0)) for e in experts)
    if total <= 0:
        return {c: 0 for c in cutoffs}
    out = {}
    acc = 0.0
    pending = list(cutoffs)
    for i, e in enumerate(experts, 1):
        acc += float(e.get("weight", 0.0))
        pct = 100.0 * acc / total
        while pending and pct >= pending[0]:
            out[pending.pop(0)] = i
    for c in pending:
        out[c] = len(experts)
    return out


def parse(path):
    d = json.load(open(path))
    cs = {row["n"]: row for row in d.get("cache_summary", [])}
    layers = d.get("layers_detail", [])
    n_expert = d.get("experts") or 256
    uniq = sorted(l.get("unique_experts", 0) for l in layers)
    print(f"model={d.get('model')}  layers={d.get('layers')}  n_expert={n_expert}")
    print(f"total_selections={d.get('selections')}\n")
    print("LRU cache-hit curve (how much of the routed traffic a K-expert/layer cache serves):")
    print(f"  {'K':>4}  {'hit_rate':>9}  {'weighted_hit_rate':>18}")
    for k in sorted(cs):
        r = cs[k]
        print(f"  {k:>4}  {r['hit_rate']*100:8.2f}%  {r['weighted_hit_rate']*100:17.2f}%")
    if uniq:
        import statistics
        print(f"\nunique experts routed / layer (of {n_expert}): "
              f"min {uniq[0]} median {int(statistics.median(uniq))} max {uniq[-1]}")
    # the headline numbers for the pruned-PRO question
    for k in (16, 24, 32):
        if k in cs:
            print(f"=> a {k}-expert/layer resident cache serves "
                  f"{cs[k]['weighted_hit_rate']*100:.1f}% of routed weight")

    if layers:
        print("\nTop-K experts needed to cover router gate weight (median across layers):")
        import statistics
        by_cut = {c: [] for c in (50.0, 80.0, 90.0, 95.0, 99.0)}
        for layer in layers:
            cuts = topk_weight_cutoffs(layer)
            for c, k in cuts.items():
                by_cut[c].append(k)
        for c, vals in by_cut.items():
            vals = sorted(vals)
            if vals:
                print(f"  {c:>4.0f}%  median={int(statistics.median(vals)):3d} "
                      f"p90={vals[int(0.9 * (len(vals)-1))]:3d} max={vals[-1]:3d}")

        ranked = []
        for layer in layers:
            cuts = topk_weight_cutoffs(layer)
            ranked.append((cuts.get(95.0, 0), layer.get("unique_experts", 0),
                           layer.get("layer"), layer.get("selections", 0),
                           layer.get("avg_adjacent_jaccard", 0.0)))
        print("\nMost concentrated layers by top-K@95% weight:")
        for k95, uniq, lid, sel, jac in sorted(ranked)[:10]:
            print(f"  layer={lid:2d} k95={k95:3d} unique={uniq:3d} "
                  f"selections={sel:7d} adjacent_jaccard={jac:.3f}")
        print("\nLeast concentrated layers by top-K@95% weight:")
        for k95, uniq, lid, sel, jac in sorted(ranked)[-10:]:
            print(f"  layer={lid:2d} k95={k95:3d} unique={uniq:3d} "
                  f"selections={sel:7d} adjacent_jaccard={jac:.3f}")


def expert_weight_vector(layer, n_expert):
    vec = [0.0] * n_expert
    for row in layer.get("top_experts", []):
        eid = int(row.get("id", -1))
        if 0 <= eid < n_expert:
            vec[eid] = float(row.get("weight", 0.0))
    total = sum(vec)
    if total > 0:
        vec = [v / total for v in vec]
    return vec


def js_divergence(p, q):
    m = [(a + b) * 0.5 for a, b in zip(p, q)]
    def kl(a, b):
        out = 0.0
        for x, y in zip(a, b):
            if x > 0 and y > 0:
                out += x * math.log2(x / y)
        return out
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def top_set(layer, k):
    return {int(row["id"]) for row in layer.get("top_experts", [])[:k]}


def compare_profiles(old_path, new_path):
    old = json.load(open(old_path))
    new = json.load(open(new_path))
    n_expert = int(old.get("experts") or new.get("experts") or 256)
    old_layers = {int(r["layer"]): r for r in old.get("layers_detail", [])}
    new_layers = {int(r["layer"]): r for r in new.get("layers_detail", [])}
    common = sorted(set(old_layers) & set(new_layers))
    rows = []
    for lid in common:
        a = old_layers[lid]
        b = new_layers[lid]
        p = expert_weight_vector(a, n_expert)
        q = expert_weight_vector(b, n_expert)
        jsd = js_divergence(p, q)
        ov16 = len(top_set(a, 16) & top_set(b, 16)) / 16.0
        ov32 = len(top_set(a, 32) & top_set(b, 32)) / 32.0
        rows.append({
            "layer": lid,
            "jsd": jsd,
            "top16_overlap": ov16,
            "top32_overlap": ov32,
            "old_unique": a.get("unique_experts", 0),
            "new_unique": b.get("unique_experts", 0),
            "old_k95": topk_weight_cutoffs(a).get(95.0, 0),
            "new_k95": topk_weight_cutoffs(b).get(95.0, 0),
        })
    if not rows:
        print("no comparable layers")
        return
    import statistics
    print(f"old={old_path}")
    print(f"new={new_path}")
    print(f"layers={len(rows)} n_expert={n_expert}")
    print(f"median_jsd={statistics.median(r['jsd'] for r in rows):.6f}")
    print(f"median_top16_overlap={statistics.median(r['top16_overlap'] for r in rows)*100:.1f}%")
    print(f"median_top32_overlap={statistics.median(r['top32_overlap'] for r in rows)*100:.1f}%")
    print("\nMost changed layers by weighted JS divergence:")
    for r in sorted(rows, key=lambda x: x["jsd"], reverse=True)[:12]:
        print(f"  layer={r['layer']:2d} jsd={r['jsd']:.6f} "
              f"top16={r['top16_overlap']*100:5.1f}% top32={r['top32_overlap']*100:5.1f}% "
              f"k95 {r['old_k95']:3d}->{r['new_k95']:3d} "
              f"unique {r['old_unique']:3d}->{r['new_unique']:3d}")


def make_mask(profile_path, keep_k, out_path, by="weight"):
    d = json.load(open(profile_path))
    n_layer = int(d.get("layers") or 43)
    n_expert = int(d.get("experts") or 256)
    layers = {int(r["layer"]): r for r in d.get("layers_detail", [])}
    keep_k = max(0, min(int(keep_k), n_expert))
    metric = "weight" if by != "count" else "count"
    pruned = 0
    with open(out_path, "w") as f:
        for lid in range(n_layer):
            layer = layers.get(lid, {})
            if layer.get("hash_router"):
                f.write("0" * n_expert + "\n")
                continue
            experts = sorted(
                layer.get("top_experts", []),
                key=lambda row: (float(row.get(metric, 0.0)), int(row.get("id", -1))),
                reverse=True,
            )
            keep = {int(row["id"]) for row in experts[:keep_k]}
            line = []
            for eid in range(n_expert):
                prune = eid not in keep
                if prune:
                    pruned += 1
                line.append("1" if prune else "0")
            f.write("".join(line) + "\n")
    print(f"mask -> {out_path}")
    print(f"layers={n_layer} experts={n_expert} keep_k={keep_k} by={metric} pruned={pruned}")


def sorted_experts_for_layer(layer, n_expert, metric):
    by_id = {}
    for row in layer.get("top_experts", []):
        eid = int(row.get("id", -1))
        if 0 <= eid < n_expert:
            by_id[eid] = row
    rows = []
    for eid in range(n_expert):
        row = by_id.get(eid, {"id": eid, "count": 0, "weight": 0.0})
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (float(row.get(metric, 0.0)), int(row.get("id", -1))),
        reverse=True,
    )


def write_keep_sets(out_path, n_layer, n_expert, hash_layers, keep_sets):
    pruned = 0
    with open(out_path, "w") as f:
        for lid in range(n_layer):
            if lid in hash_layers:
                f.write("0" * n_expert + "\n")
                continue
            keep = keep_sets.get(lid, set())
            line = []
            for eid in range(n_expert):
                prune = eid not in keep
                if prune:
                    pruned += 1
                line.append("1" if prune else "0")
            f.write("".join(line) + "\n")
    return pruned


def make_global_mask(profile_path, keep_k_equiv, out_path, by="weight", min_keep=0):
    d = json.load(open(profile_path))
    n_layer = int(d.get("layers") or 43)
    n_expert = int(d.get("experts") or 256)
    layers = {int(r["layer"]): r for r in d.get("layers_detail", [])}
    hash_layers = {lid for lid, layer in layers.items() if layer.get("hash_router")}
    routed_layers = [lid for lid in range(n_layer) if lid not in hash_layers]
    metric = "weight" if by != "count" else "count"
    keep_k_equiv = max(0, min(int(keep_k_equiv), n_expert))
    min_keep = max(0, min(int(min_keep), keep_k_equiv))
    target = keep_k_equiv * len(routed_layers)
    keep_sets = {lid: set() for lid in routed_layers}
    candidates = []
    for lid in routed_layers:
        ranked = sorted_experts_for_layer(layers.get(lid, {}), n_expert, metric)
        for row in ranked[:min_keep]:
            keep_sets[lid].add(int(row["id"]))
        for row in ranked[min_keep:]:
            candidates.append((float(row.get(metric, 0.0)), lid, int(row["id"])))
    kept = sum(len(v) for v in keep_sets.values())
    for _score, lid, eid in sorted(candidates, reverse=True):
        if kept >= target:
            break
        if eid in keep_sets[lid]:
            continue
        keep_sets[lid].add(eid)
        kept += 1
    pruned = write_keep_sets(out_path, n_layer, n_expert, hash_layers, keep_sets)
    counts = sorted((len(keep_sets.get(lid, set())), lid) for lid in routed_layers)
    print(f"mask -> {out_path}")
    print(f"layers={n_layer} routed_layers={len(routed_layers)} experts={n_expert} "
          f"keep_k_equiv={keep_k_equiv} by={metric} min_keep={min_keep} kept={kept} pruned={pruned}")
    if counts:
        import statistics
        vals = [c for c, _lid in counts]
        print(f"kept/layer min={vals[0]} median={int(statistics.median(vals))} max={vals[-1]}")
        print("lowest kept layers: " + ", ".join(f"{lid}:{c}" for c, lid in counts[:8]))
        print("highest kept layers: " + ", ".join(f"{lid}:{c}" for c, lid in counts[-8:]))


def make_coverage_mask(profile_path, coverage_pct, out_path, min_keep=0, max_keep=256):
    d = json.load(open(profile_path))
    n_layer = int(d.get("layers") or 43)
    n_expert = int(d.get("experts") or 256)
    layers = {int(r["layer"]): r for r in d.get("layers_detail", [])}
    hash_layers = {lid for lid, layer in layers.items() if layer.get("hash_router")}
    target_pct = max(0.0, min(float(coverage_pct), 100.0))
    min_keep = max(0, min(int(min_keep), n_expert))
    max_keep = max(min_keep, min(int(max_keep), n_expert))
    keep_sets = {}
    for lid in range(n_layer):
        if lid in hash_layers:
            continue
        ranked = sorted_experts_for_layer(layers.get(lid, {}), n_expert, "weight")
        total = sum(float(row.get("weight", 0.0)) for row in ranked)
        keep = set()
        acc = 0.0
        for row in ranked:
            if len(keep) >= max_keep:
                break
            eid = int(row["id"])
            keep.add(eid)
            acc += float(row.get("weight", 0.0))
            if len(keep) >= min_keep and (total <= 0 or (100.0 * acc / total) >= target_pct):
                break
        keep_sets[lid] = keep
    pruned = write_keep_sets(out_path, n_layer, n_expert, hash_layers, keep_sets)
    counts = sorted((len(keep_sets.get(lid, set())), lid) for lid in keep_sets)
    print(f"mask -> {out_path}")
    print(f"layers={n_layer} routed_layers={len(keep_sets)} experts={n_expert} "
          f"coverage={target_pct:.2f}% min_keep={min_keep} max_keep={max_keep} pruned={pruned}")
    if counts:
        import statistics
        vals = [c for c, _lid in counts]
        print(f"kept/layer min={vals[0]} median={int(statistics.median(vals))} max={vals[-1]} "
              f"total_kept={sum(vals)}")
        print("lowest kept layers: " + ", ".join(f"{lid}:{c}" for c, lid in counts[:8]))
        print("highest kept layers: " + ", ".join(f"{lid}:{c}" for c, lid in counts[-8:]))


def make_hotlist(profile_path, out_path, limit=4096, mode="balanced", by="count", scope="routed-only"):
    d = json.load(open(profile_path))
    n_layer = int(d.get("layers") or 43)
    n_expert = int(d.get("experts") or 256)
    layers = {int(r["layer"]): r for r in d.get("layers_detail", [])}
    metric = "weight" if by == "weight" else "count"
    include_hash = scope == "all"
    layer_ids = [
        lid for lid in range(n_layer)
        if include_hash or not layers.get(lid, {}).get("hash_router")
    ]
    ranked = {}
    for lid in layer_ids:
        ranked[lid] = sorted_experts_for_layer(layers.get(lid, {}), n_expert, metric)

    chosen = []
    if mode == "global":
        candidates = []
        for lid in layer_ids:
            for row in ranked[lid]:
                candidates.append((float(row.get(metric, 0.0)), lid, row))
        for _score, lid, row in sorted(candidates, reverse=True):
            if len(chosen) >= int(limit):
                break
            if float(row.get(metric, 0.0)) <= 0:
                continue
            chosen.append((lid, row))
    else:
        rank = 0
        while len(chosen) < int(limit):
            added = 0
            for lid in layer_ids:
                rows = ranked[lid]
                if rank >= len(rows):
                    continue
                row = rows[rank]
                if float(row.get(metric, 0.0)) <= 0:
                    continue
                chosen.append((lid, row))
                added += 1
                if len(chosen) >= int(limit):
                    break
            if added == 0:
                break
            rank += 1

    with open(out_path, "w") as f:
        f.write("# ds4 expert hotlist v1\n")
        f.write(f"# source {profile_path}\n")
        f.write(f"# mode {mode} by {metric} scope {scope} limit {limit}\n")
        f.write("# columns: layer expert hits weight\n")
        for lid, row in chosen:
            f.write(f"{lid} {int(row['id'])} {int(row.get('count', 0))} "
                    f"{float(row.get('weight', 0.0)):.17g}\n")

    from collections import Counter
    counts = Counter(lid for lid, _row in chosen)
    vals = sorted(counts.values())
    print(f"hotlist -> {out_path}")
    print(f"mode={mode} by={metric} scope={scope} limit={limit} loaded={len(chosen)} "
          f"layers={len(counts)} min={vals[0] if vals else 0} "
          f"max={vals[-1] if vals else 0}")
    if counts:
        print("lowest layers: " + ", ".join(f"{lid}:{c}" for lid, c in sorted(counts.items(), key=lambda kv: kv[1])[:8]))
        print("highest layers: " + ", ".join(f"{lid}:{c}" for lid, c in sorted(counts.items(), key=lambda kv: kv[1])[-8:]))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "drive":
        drive(sys.argv[2].rstrip("/"), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif len(sys.argv) >= 5 and sys.argv[1] == "drive-jsonl":
        drive_jsonl(sys.argv[2].rstrip("/"), sys.argv[3],
                    int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 96)
    elif len(sys.argv) >= 3 and sys.argv[1] == "parse":
        parse(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        compare_profiles(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == "make-mask":
        make_mask(sys.argv[2], int(sys.argv[3]), sys.argv[4],
                  sys.argv[5] if len(sys.argv) > 5 else "weight")
    elif len(sys.argv) >= 5 and sys.argv[1] == "make-global-mask":
        make_global_mask(sys.argv[2], int(sys.argv[3]), sys.argv[4],
                         sys.argv[5] if len(sys.argv) > 5 else "weight",
                         int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    elif len(sys.argv) >= 5 and sys.argv[1] == "make-coverage-mask":
        make_coverage_mask(sys.argv[2], float(sys.argv[3]), sys.argv[4],
                           int(sys.argv[5]) if len(sys.argv) > 5 else 0,
                           int(sys.argv[6]) if len(sys.argv) > 6 else 256)
    elif len(sys.argv) >= 4 and sys.argv[1] == "make-hotlist":
        make_hotlist(sys.argv[2], sys.argv[3],
                     int(sys.argv[4]) if len(sys.argv) > 4 else 4096,
                     sys.argv[5] if len(sys.argv) > 5 else "balanced",
                     sys.argv[6] if len(sys.argv) > 6 else "count",
                     sys.argv[7] if len(sys.argv) > 7 else "routed-only")
    else:
        sys.exit(__doc__)
