import numpy as np

from .fft2d import *

def single_slit(xs, ys, wx, wy, x0=0e0):
    _, dx = grid_params(xs)
    _, dy = grid_params(ys)
    epsx = dx / 10
    epsy = dy / 10

    profile_x = (np.abs(xs - x0) <= wx/2 + epsx) + (np.abs(xs - x0) <= wx/2 + epsx)
    profile_y = (np.abs(ys) <= wy/2 + epsy)
    return profile_x[:,np.newaxis] * profile_y[np.newaxis, :]

def double_slit(xs, ys, wx, wy, pitch, x0=0e0):
    _, dx = grid_params(xs)
    _, dy = grid_params(ys)
    epsx = dx / 10
    epsy = dy / 10

    x1 = x0 + pitch / 2
    x2 = x0 - pitch / 2
    profile_x = (np.abs(xs - x1) <= wx/2 + epsx) + (np.abs(xs - x2) <= wx/2 + epsx)
    profile_y = (np.abs(ys) <= wy/2 + epsy)
    return profile_x[:,np.newaxis] * profile_y[np.newaxis, :]

def pinhole(xs, ys, d, x0=0e0):
    return (xs[:,np.newaxis]**2 + ys[np.newaxis,:]**2 < d**2)
