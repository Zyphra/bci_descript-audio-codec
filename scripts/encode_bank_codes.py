"""Stage 2 of the train-set cross-channel study: encode a sharded multichannel bank
(scripts/make_train_multichannel_bank.py) with one DAC checkpoint and save code indices.

Output <output>/<label>/shard_XXXX.npy  int16 [rows, n_codebooks, frames]  (frames trimmed by --trim samples each end,
as in scripts/cross_channel_entropy.py), plus <output>/<label>/meta.json (hop, K, n_codebooks, frames, trim, checkpoint).

Usage:
  python scripts/encode_bank_codes.py --run runs/RD_hop_006 --label hop8_s0 \
      --bank analysis/cross_channel_train_2026-11-04/bank --output analysis/cross_channel_train_2026-11-04/codes
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dac.model import DAC
from evaluate_eeg import resolve_checkpoint

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--label", required=True)
p.add_argument("--bank", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
p.add_argument("--device", default="cuda:0"); p.add_argument("--batch-size", type=int, default=512)
p.add_argument("--trim", type=int, default=128)
a = p.parse_args()
out = a.output / a.label; out.mkdir(parents=True, exist_ok=True)
ckpt = resolve_checkpoint(a.run)
model = DAC.load(str(ckpt), strict=True).to(a.device).eval()
hop = int(np.prod(model.encoder_rates)); K = model.codebook_size; rate = 256
shards = sorted(a.bank.glob("shard_*.npz")); t0 = time.time(); n_rows = 0
for i, sh in enumerate(shards):
    dst = out / (sh.stem + ".npy")
    if dst.exists(): continue
    x = np.load(sh)["audio"]
    codes = []
    with torch.inference_mode():
        for s in range(0, len(x), a.batch_size):
            b = torch.from_numpy(x[s:s + a.batch_size, None]).to(a.device)
            _, c, _, _, _ = model.encode(model.preprocess(b, rate)); codes.append(c.cpu().numpy())
    codes = np.concatenate(codes)[:, :, a.trim // hop: -(a.trim // hop)]
    assert codes.max() < 32768
    np.save(dst, codes.astype(np.int16)); n_rows += len(codes)
    if (i + 1) % 20 == 0 or i == len(shards) - 1:
        print(f"{a.label}: {i+1}/{len(shards)} shards, {n_rows} rows, {(time.time()-t0)/60:.1f} min", flush=True)
(out / "meta.json").write_text(json.dumps(dict(label=a.label, run=a.run, checkpoint=str(ckpt), hop=hop, K=K,
    n_codebooks=int(model.n_codebooks), frames=int(codes.shape[2]), trim=a.trim, bank=str(a.bank.resolve()))))
print(f"done {a.label}: {(time.time()-t0)/60:.1f} min", flush=True)
