"""Shared scalar-quantized transform baseline and evaluator-compatible artifacts.

Rates are empirical marginal symbol entropies, not actual compressed file sizes.
Global coefficient allocation is fitted on the input bank, as in mdct_coder.py;
these are descriptive in-bank baselines, not held-out rate-control estimates.
Saved integer codes plus step and transform metadata suffice to reconstruct.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np


def fingerprint(x):
    # Same definition as evaluate_eeg.fingerprint.
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def entropy(q):
    _, counts = np.unique(q, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def quantize(X, variance, theta):
    step = np.sqrt(12 * theta)
    active = variance > theta
    q = np.where(active, np.rint(X / step), 0).astype(np.int64)
    H = np.array([entropy(q[..., k]) if active[k] else 0.0 for k in range(X.shape[-1])])
    return q, H, step, active


def tune(X, variance, target, fps):
    """Bracket target; retain best sampled point at or below budget.

    Rounding gives a staircase rate curve, so achieved rate is always reported.
    step^2/12 is a high-resolution approximation, not measured distortion.
    """
    maximum = float(variance.max())
    if maximum == 0:
        return 1.0, *quantize(X, variance, 1.0)
    hi = maximum * (1 + 1e-12)
    lo = hi
    for _ in range(80):
        lo *= 0.25
        if fps * quantize(X, variance, lo)[1].sum() >= target:
            break
    else:
        raise ValueError('Target exceeds empirical entropy attainable on this bank')
    best = (hi, *quantize(X, variance, hi))
    for _ in range(36):
        mid = np.sqrt(lo * hi)
        q, H, step, active = quantize(X, variance, mid)
        achieved = fps * H.sum()
        if achieved <= target:
            hi = mid
            if H.sum() >= best[2].sum():
                best = (mid, q, H, step, active)
        else:
            lo = mid
    return best


def run(transform_class, kind):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--N', type=int, default=128, help='nonoverlapping block length in samples')
    p.add_argument('--targets', type=float, nargs='+', default=[50, 102, 204, 405])
    p.add_argument('--rate', type=int, help='sample rate; must match bank metadata if present')
    a = p.parse_args()
    with np.load(a.inputs, allow_pickle=False) as z:
        x = np.asarray(z['audio'], dtype=np.float64)
        bank_rate = int(z['sample_rate']) if 'sample_rate' in z else None
    rate = a.rate or bank_rate or 256
    if a.rate and bank_rate and a.rate != bank_rate:
        raise ValueError('Sample rate differs from input bank')
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('audio must be a nonempty finite [windows, samples] array')
    if rate <= 0 or any(not np.isfinite(t) or t <= 0 for t in a.targets):
        raise ValueError('Rate and targets must be positive and finite')
    transform = transform_class(a.N)
    B, T = x.shape
    padding = (-T) % a.N
    blocks = np.pad(x, ((0, 0), (0, padding))).reshape(B, -1, a.N)
    X = transform.forward(blocks)
    np.testing.assert_allclose(transform.inverse(X), blocks, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.sum(X ** 2), np.sum(blocks ** 2), rtol=1e-12, atol=1e-12)
    variance = X.reshape(-1, a.N).var(axis=0)
    fps = rate / a.N
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in a.targets:
        theta, q, H, step, active = tune(X, variance, target, fps)
        y = transform.inverse(q * step).reshape(B, -1)[:, :T]
        achieved = float(fps * H.sum())
        mse = float(np.mean((y - x) ** 2))
        label = f'{kind}{a.N}_{target:g}bps'
        np.savez_compressed(a.output / f'{label}.npz', reconstruction=y.astype(np.float32),
                            input_sha256=fingerprint(x.astype(np.float32)), codes=q,
                            step=step, active=active, theta=theta, coefficient_entropy=H,
                            transform=kind, N=a.N, sample_rate=rate, original_length=T,
                            padding=padding, bits_per_s=achieved)
        row = dict(label=label, N=a.N, target_bits_per_s=target, bits_per_s=achieved,
                   finite_window_bits_per_s=float(H.sum() * blocks.shape[1] * rate / T),
                   theta=theta, coded_coefficients=int(active.sum()), mse=mse)
        rows.append(row)
        print(f'{label}: {achieved:.3f} bits/s, {active.sum()}/{a.N} active, MSE={mse:.6g}', flush=True)
    with open(a.output / f'sweep_{kind}_N{a.N}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
