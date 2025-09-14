import numpy as np
from scipy import interpolate

# local libraries
from .fft2d import *

# constant
pi2 = np.pi * 2


def propagate2d_angular_spectrum(field1s, x1s, y1s, zprop=None, k=None, evanescent=False, interpolate=False, \
                                 return_exp_factors=False, return_kzs=False):

    if zprop is None: raise ValueError(f"propagate2d(): Invalid argument. zprop={zprop}")
    if k is None: raise ValueError(f"propagate2d(): Invalid argument. k={k}")

    if evanescent: raise NotImplementedError(f"propagate2d_angular_spectrum(): Evanescent components are not included in the current implementation.")
    if interpolate: raise NotImplementedError(f"propagate2d_angular_spectrum(): Interpolation functionality has not been implemented.")

    n1x, d1x = grid_params(x1s)
    n1y, d1y = grid_params(y1s)
    kx1s = np.fft.fftfreq(n1x, d1x) * pi2
    ky1s = np.fft.fftfreq(n1y, d1y) * pi2

    field1s_k = np.fft.fft2(field1s)

    ktkts = k**2 - kx1s[:,np.newaxis]**2 - ky1s[np.newaxis,:]**2
    mask_k = (ktkts > 0) # propagating wave
    kzs = np.sqrt(ktkts * mask_k)
    exp_factors = np.exp(1j * kzs * zprop) * mask_k

    field2s_k = field1s_k * exp_factors * mask_k
    field2s = np.fft.ifft2(field2s_k) # (n1x, n1y)

    if return_exp_factors:
        assert not return_kzs
        return field2s, field2s_k, field1s_k, exp_factors

    if return_kzs:
        assert not return_exp_factors
        return field2s, field2s_k, field1s_k, kzs

    return field2s, field2s_k, field1s_k
