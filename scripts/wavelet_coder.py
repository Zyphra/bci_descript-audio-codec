"""Orthonormal Haar (db1) wavelet coder on nonoverlapping power-of-two blocks.

Full multilevel decomposition, packed [coarsest approximation, coarsest detail,
..., finest detail]. Exactly N real coefficients per N samples. Allocation and
entropy are per coefficient position, matching the MDCT baseline convention.
Haar is a simple baseline, not a test of all wavelet families; its piecewise
constant basis and block boundaries can limit smooth EEG reconstruction.

python scripts/wavelet_coder.py --inputs BANK.npz --output DIR --N 128
"""
import numpy as np
from transform_coder import run


class Haar:
    def __init__(self, N):
        if N < 2 or N & (N - 1):
            raise ValueError('Haar N must be a power of two >= 2')
        self.N = N

    def forward(self, x):
        out = np.array(x, dtype=np.float64, copy=True)
        n = self.N
        while n > 1:
            even = out[..., :n:2].copy(); odd = out[..., 1:n:2].copy()
            out[..., :n//2] = (even + odd) / np.sqrt(2)
            out[..., n//2:n] = (even - odd) / np.sqrt(2)
            n //= 2
        return out

    def inverse(self, X):
        out = np.array(X, dtype=np.float64, copy=True)
        n = 2
        while n <= self.N:
            a = out[..., :n//2].copy(); d = out[..., n//2:n].copy()
            out[..., :n:2] = (a + d) / np.sqrt(2)
            out[..., 1:n:2] = (a - d) / np.sqrt(2)
            n *= 2
        return out


if __name__ == '__main__':
    run(Haar, 'haar')
