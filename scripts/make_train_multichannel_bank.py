"""Build a sharded multi-channel bank from a random subset of the Rand10k TRAIN split.

Purpose: populate the 8192x8192 code-pair tables that the val bank (analysis/cross_channel_2026-10-23)
leaves at < 0.25 pairs per cell, so the cross-channel MI estimate converges (see scripts/cross_channel_entropy.py).
The bank is model-independent: 5 s windows of every EEG channel, each channel-window normalized on its own
with the loader rule (EEGNormalize: zero-mean, scale to target_std, clip). No notch.

Sampling: recordings in random order (seeded), non-epoched only, until --target-channel-seconds is reached.
Within a recording, windows are cut at --stride from t=0, all channels at once; at most --max-windows-per-rec
windows per recording, evenly spaced, so one long high-density recording cannot dominate the bank.

Output <output>/shard_XXXX.npz (uncompressed), same keys as make_multichannel_bank.py so downstream code can
load one shard at a time:
  audio [n, T] float32, window_id [n] int32 (global), channel_idx [n] int16, channel_name [n] str,
  pos [n, 3] float32, n_channels [n_windows_in_shard] int16, sample_rate, provenance_json
plus <output>/index.json: per-recording records, totals, settings.

Usage (venv_dac has mne):
  ../venv_dac/bin/python scripts/make_train_multichannel_bank.py \
    --manifest analysis/cross_channel_train_2026-11-04/train_manifest.csv \
    --output analysis/cross_channel_train_2026-11-04/bank --target-channel-seconds 1.2e8
"""
import argparse, csv, json, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")


def normalize(x, target_std, clip):
    x = x - x.mean(-1, keepdims=True)
    sd = np.maximum(x.std(-1, keepdims=True), 1e-8)
    return np.clip(x * (target_std / sd), -clip, clip).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--fif-root", type=Path, default=Path("/data/groups/bci"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target-channel-seconds", type=float, default=1.2e8)
    ap.add_argument("--window", type=float, default=5.0); ap.add_argument("--stride", type=float, default=5.0)
    ap.add_argument("--max-windows-per-rec", type=int, default=720)      # 1 h of 5 s windows
    ap.add_argument("--shard-rows", type=int, default=100_000)           # 100k x 1280 x 4 B = 512 MB
    ap.add_argument("--target-std", type=float, default=0.3); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--min-channels", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import mne
    a.output.mkdir(parents=True, exist_ok=True)
    rate = 256; T = int(round(a.window * rate)); S = int(round(a.stride * rate))

    recs = [r for r in csv.DictReader(open(a.manifest)) if r["is_epoched"] in ("0", "false", "False")]
    rng = np.random.default_rng(a.seed); order = rng.permutation(len(recs))

    shard, shard_n, shard_id = [], 0, 0
    def flush():
        nonlocal shard, shard_n, shard_id
        if not shard: return
        out = a.output / f"shard_{shard_id:04d}.npz"
        np.savez(out, audio=np.concatenate([s["audio"] for s in shard]),
                 window_id=np.concatenate([s["window_id"] for s in shard]).astype(np.int32),
                 channel_idx=np.concatenate([s["channel_idx"] for s in shard]).astype(np.int16),
                 channel_name=np.concatenate([s["channel_name"] for s in shard]),
                 pos=np.concatenate([s["pos"] for s in shard]).astype(np.float32),
                 n_channels=np.concatenate([s["n_channels"] for s in shard]).astype(np.int16),
                 sample_rate=rate, provenance_json=json.dumps({"shard": shard_id, "recordings": [s["rec"] for s in shard]}))
        print(f"  wrote {out.name}: {shard_n} rows", flush=True)
        shard, shard_n, shard_id = [], 0, shard_id + 1

    total_cs, total_windows, next_wid, records, skipped = 0.0, 0, 0, [], []
    t0 = time.time()
    for k, idx in enumerate(order):
        if total_cs >= a.target_channel_seconds: break
        rec = recs[idx]; path = a.fif_root / rec["out_key"]
        try:
            r = mne.io.read_raw_fif(path, preload=False, verbose=False)
            if int(round(r.info["sfreq"])) != rate: skipped.append((rec["out_key"], "sfreq")); continue
            picks = mne.pick_types(r.info, meg=False, eeg=True, exclude="bads")
            if len(picks) < a.min_channels: skipped.append((rec["out_key"], "few_channels")); continue
            n_win = (r.n_times - T) // S + 1
            if n_win < 1: skipped.append((rec["out_key"], "short")); continue
            starts = np.arange(n_win) * S
            if n_win > a.max_windows_per_rec:
                starts = starts[np.linspace(0, n_win - 1, a.max_windows_per_rec).round().astype(int)]
            pos_all = np.stack([r.info["chs"][p]["loc"][:3] for p in picks]).astype(np.float32)
            names_all = np.array([r.ch_names[p] for p in picks])
            # read contiguous runs of windows in one get_data call each
            kept_rows, kept_windows = 0, 0
            cur = [starts[0]]
            runs = []
            for s_ in starts[1:]:
                if s_ == cur[-1] + S: cur.append(s_)
                else: runs.append(cur); cur = [s_]
            runs.append(cur)
            for run in runs:
                x = r.get_data(picks=picks, start=int(run[0]), stop=int(run[-1] + T))     # [C, L]
                for j, st in enumerate(run):
                    xw = x[:, j * S: j * S + T]
                    keep = np.where(np.isfinite(xw).all(1) & (xw.std(1) > 1e-12))[0]
                    if len(keep) < a.min_channels: continue
                    xn = normalize(xw[keep], a.target_std, a.clip)
                    shard.append(dict(audio=xn, window_id=np.full(len(keep), next_wid), channel_idx=np.arange(len(keep)),
                                      channel_name=names_all[keep], pos=pos_all[keep], n_channels=np.array([len(keep)]),
                                      rec=rec["out_key"]))
                    shard_n += len(keep); kept_rows += len(keep); kept_windows += 1; next_wid += 1
                    if shard_n >= a.shard_rows: flush()
            cs = kept_rows * a.window; total_cs += cs; total_windows += kept_windows
            records.append(dict(out_key=rec["out_key"], dataset=rec["dataset"], subject=rec["subject"], n_channels=int(len(picks)),
                                windows=kept_windows, channel_windows=kept_rows, first_window_id=next_wid - kept_windows))
        except Exception as e:
            skipped.append((rec["out_key"], f"error: {type(e).__name__}: {e}"[:200])); continue
        if len(records) % 25 == 0:
            print(f"{len(records)} recs ({k+1} tried) | {total_windows} windows | {total_cs/1e6:.1f}M channel-s "
                  f"of {a.target_channel_seconds/1e6:.0f}M | {(time.time()-t0)/60:.1f} min", flush=True)
    flush()
    index = dict(settings=vars(a) | {"manifest": str(a.manifest), "fif_root": str(a.fif_root), "output": str(a.output)},
                 sample_rate=rate, window_samples=T, total_channel_seconds=total_cs, total_windows=total_windows,
                 total_channel_windows=int(total_cs / a.window), n_shards=shard_id, recordings=records, skipped=skipped,
                 pipeline=["EEGNormalize"], evaluation_settings={"target_std": a.target_std, "clip": a.clip})
    (a.output / "index.json").write_text(json.dumps(index, indent=1))
    print(f"done: {len(records)} recordings, {total_windows} windows, {total_cs/1e6:.1f}M channel-seconds, "
          f"{shard_id} shards, {len(skipped)} skipped, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
