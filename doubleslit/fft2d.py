import numpy as np

def swap_order(fs):
    fs_new = np.zeros_like(fs)
    shape = fs.shape
    if len(shape)==1:
        fs_new = np.roll(fs, shape[0]//2)
    elif len(shape)==2:
        tmp = np.roll(fs, shape[0]//2, axis=0)
        fs_new = np.roll(tmp, shape[1]//2, axis=1)
    else:
        raise ValueError(f"swap_order(): Invalid arguments. fs.shape={fs.shape}")
    return fs_new

def is_odd(nx):
    return nx % 2

def grid_normal(nx, dx, dtype=np.float64): # [0,dx,...,dx*(nx-1)]
    assert not is_odd(nx), f"Number of sampling points must be even number. (nx={nx})"
    return np.linspace(0, nx*dx, num=nx, endpoint=False, dtype=dtype)

def grid_symmetric(nx, dx, dtype=np.float64): # [-dx*nx//2,...,dx*(nx//2-1)]
    return grid_normal(nx, dx, dtype=dtype) - dx*(nx//2)

def grid_shifted(nx, dx): # [0,...,dx*(nx//2-1),-dx*nx//2,...,-dx]
    return swap_order(grid_symmetric(nx, dx))

def grid_params(xs):
    nx = xs.shape[0]
    dx = xs[1] - xs[0]
    return nx, dx
