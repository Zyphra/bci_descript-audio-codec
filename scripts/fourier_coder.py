"""Real orthonormal block Fourier coder; no overlap or taper.

Each even-length N-sample block maps to exactly N real coordinates: DC,
Nyquist, sqrt(2)*real(interior FFT), sqrt(2)*imag(interior FFT). The sqrt(2)
accounts for omitted conjugate frequencies. Both quadratures are quantized;
phase is not discarded. Blocking can cause boundary artifacts.

python scripts/fourier_coder.py --inputs BANK.npz --output DIR --N 128
"""
import numpy as np
from transform_coder import run


class Fourier:
    def __init__(self, N):
        if N < 2 or N % 2:
            raise ValueError('Fourier N must be an even integer >= 2')
        self.N = N

    def forward(self, x):
        z = np.fft.rfft(x, axis=-1, norm='ortho')
        return np.concatenate([z[..., :1].real, z[..., -1:].real,
                               np.sqrt(2) * z[..., 1:-1].real,
                               np.sqrt(2) * z[..., 1:-1].imag], axis=-1)

    def inverse(self, X):
        m = self.N // 2 - 1
        z = np.empty(X.shape[:-1] + (self.N // 2 + 1,), dtype=np.complex128)
        z[..., 0] = X[..., 0]; z[..., -1] = X[..., 1]
        z[..., 1:-1] = (X[..., 2:2+m] + 1j * X[..., 2+m:]) / np.sqrt(2)
        return np.fft.irfft(z, n=self.N, axis=-1, norm='ortho')


if __name__ == '__main__':
    run(Fourier, 'fourier')
