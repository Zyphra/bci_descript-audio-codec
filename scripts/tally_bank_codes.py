"""Stage 3 of the train-set cross-channel study: MI / H between code streams from dense joint-count tables.

Same quantities and pair sets as scripts/cross_channel_entropy.py, but computed from saved codes
(scripts/encode_bank_codes.py) with np.bincount into a K x K table per (pair set, codebook), so the
estimate is the plug-in MI = H(A) + H(B) - H(A,B) on the pair table. With >= 10 pairs per cell the
finite-sample bias is small; --shuffle-control also computes the estimate with B permuted within each
shard, which has the same marginals and zero true MI, and reports it as MI_shuf.

Pair sets: nearest / random (--partners per channel) / farthest electrode within the window, and
temporal (same channel, previous frame). Windows never straddle shards (the bank builder flushes
between windows), so pair sets are built per shard from pos and window_id.

Output CSV columns match cross_channel_dac.csv so analysis/cross_channel_2026-10-23/summarize.py applies.

Usage:
  python scripts/tally_bank_codes.py --bank DIR/bank --codes DIR/codes/hop8_s0 --output DIR/tally/hop8_s0.csv
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--bank", type=Path, required=True); p.add_argument("--codes", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--partners", type=int, default=4); p.add_argument("--seed", type=int, default=0)
p.add_argument("--shuffle-control", action="store_true")
p.add_argument("--max-shards", type=int, default=None)
a = p.parse_args()
rng = np.random.default_rng(a.seed)
meta = json.loads((a.codes / "meta.json").read_text()); K = meta["K"]; S = meta["n_codebooks"]
SETS = ["nearest", "random", "farthest", "temporal"]
shards = sorted(a.bank.glob("shard_*.npz"))[: a.max_shards]
joint = {(ps, s): np.zeros(K * K, np.int64) for ps in SETS for s in range(S)}
joint_shuf = {k: np.zeros(K * K, np.int64) for k in joint} if a.shuffle_control else None
marg = np.zeros((S, K), np.int64); npairs = dict.fromkeys(SETS, 0); t0 = time.time()


def pair_sets(wid, pos):
    out = {"nearest": [], "random": [], "farthest": []}
    starts = np.flatnonzero(np.r_[True, wid[1:] != wid[:-1]]); ends = np.r_[starts[1:], len(wid)]
    for s0, s1 in zip(starts, ends):
        rows = np.arange(s0, s1); P = pos[rows]
        d = np.linalg.norm(P[:, None] - P[None], axis=-1); np.fill_diagonal(d, np.inf)
        has_pos = (P != 0).any()
        for i, r in enumerate(rows):
            others = np.delete(rows, i)
            if has_pos:
                out["nearest"].append((r, rows[np.argmin(d[i])])); dd = d[i].copy(); dd[i] = -1
                out["farthest"].append((r, rows[np.argmax(dd)]))
            for j in rng.choice(others, size=min(a.partners, len(others)), replace=False):
                out["random"].append((r, j))
    return {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in out.items()}


def accumulate(table, A, B):
    for s in range(0, len(A), 200_000_000):
        table += np.bincount(A[s:s + 200_000_000].astype(np.int64) * K + B[s:s + 200_000_000], minlength=K * K)


for i, sh in enumerate(shards):
    with np.load(sh) as z: wid, pos = z["window_id"], z["pos"]
    codes = np.load(a.codes / (sh.stem + ".npy"))                       # [rows, S, T] int16
    assert len(codes) == len(wid), sh
    ps = pair_sets(wid, pos)
    for s in range(S):
        marg[s] += np.bincount(codes[:, s].ravel(), minlength=K)
        for name in SETS:
            if name == "temporal": A, B = codes[:, s, :-1].ravel(), codes[:, s, 1:].ravel()
            else:
                if name not in ps or len(ps[name]) == 0: continue
                A, B = codes[ps[name][:, 0], s].ravel(), codes[ps[name][:, 1], s].ravel()
            accumulate(joint[(name, s)], A, B)
            if joint_shuf is not None: accumulate(joint_shuf[(name, s)], A, B[rng.permutation(len(B))])
            if s == 0: npairs[name] += len(A)
    if (i + 1) % 20 == 0 or i == len(shards) - 1:
        print(f"{meta['label']}: {i+1}/{len(shards)} shards, {(time.time()-t0)/60:.1f} min", flush=True)


def H(c):
    c = c[c > 0]; pr = c / c.sum(); return float(-(pr * np.log2(pr)).sum())


rows = []
Hm = [H(marg[s]) for s in range(S)]
for name in SETS:
    MI, Hc, MIs = [], [], []
    for s in range(S):
        J = joint[(name, s)].reshape(K, K)
        hj, ha, hb = H(J.ravel()), H(J.sum(1)), H(J.sum(0))
        MI.append(ha + hb - hj); Hc.append(hj - ha)
        if joint_shuf is not None:
            Js = joint_shuf[(name, s)].reshape(K, K); MIs.append(H(Js.sum(1)) + H(Js.sum(0)) - H(Js.ravel()))
    row = dict(coder="dac", label=meta["label"], pair_set=name, hop=meta["hop"], K=K,
               bits_per_s=256 / meta["hop"] * np.log2(K) * S, pairs=npairs[name], streams=S,
               H_sum=sum(Hm), Hc_sum=sum(Hc), MI_sum=sum(MI), redundancy=sum(MI) / sum(Hm),
               pairs_per_cell=npairs[name] / (K * K), MI_shuf=sum(MIs) if MIs else "")
    rows.append(row)
    print(f"  {meta['label']:14s} {name:9s} pairs={npairs[name]:>12,d} ({row['pairs_per_cell']:.1f}/cell)  H={sum(Hm):6.2f}  "
          f"MI={sum(MI):5.3f} bits/frame  redundancy={100 * row['redundancy']:5.1f}%" + (f"  MI_shuf={sum(MIs):.4f}" if MIs else ""), flush=True)
a.output.parent.mkdir(parents=True, exist_ok=True)
with open(a.output, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", a.output)
