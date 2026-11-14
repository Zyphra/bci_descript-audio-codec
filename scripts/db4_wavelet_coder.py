"""Orthonormal Daubechies-4 (db4, 8 taps) wavelet coder on nonoverlapping power-of-two blocks.

Same packing, allocation and entropy accounting as wavelet_coder.py (Haar); only the
filter changes. The DWT is periodized within each N-sample block (circular convolution),
so there are exactly N real coefficients per N samples and the transform is orthogonal
for every even length, which lets the decomposition run to a single approximation
coefficient as the Haar coder does. Filter taps are the standard db4 coefficients;
no pywt dependency. Labels are 'db4<N>_<rate>bps'.

python scripts/db4_wavelet_coder.py --inputs BANK.npz --output DIR --N 128
"""
import numpy as np
from transform_coder import run

DB4_LO = np.array([0.2303778133088965, 0.7148465705529157, 0.6308807679298589, -0.027983769416859854,
                   -0.18703481171909309, 0.030841381835560764, 0.0328830116668852, -0.010597401785069032])


class DB4:
    def __init__(self, N):
        if N < 2 or N & (N - 1):
            raise ValueError('N must be a power of two >= 2')
        self.N = N
        h = DB4_LO; L = len(h); g = ((-1) ** np.arange(L)) * h[::-1]
        self.mats = {}
        n = N
        while n > 1:                                   # one orthogonal n x n analysis matrix per level
            W = np.zeros((n, n))
            for k in range(n // 2):
                for m in range(L):
                    W[k, (2 * k + m) % n] += h[m]
                    W[n // 2 + k, (2 * k + m) % n] += g[m]
            assert np.allclose(W @ W.T, np.eye(n), atol=1e-12)
            self.mats[n] = W
            n //= 2

    def forward(self, x):
        out = np.array(x, dtype=np.float64, copy=True)
        n = self.N
        while n > 1:
            out[..., :n] = out[..., :n] @ self.mats[n].T
            n //= 2
        return out

    def inverse(self, X):
        out = np.array(X, dtype=np.float64, copy=True)
        n = 2
        while n <= self.N:
            out[..., :n] = out[..., :n] @ self.mats[n]
            n *= 2
        return out


if __name__ == '__main__':
    run(DB4, 'db4')
