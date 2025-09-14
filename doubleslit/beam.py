import numpy as np
from inspect import signature

def intensity(fs):
    return np.real(fs*np.conjugate(fs))

def power(fs, xs, ys=None):
    if len(fs.shape)==1:
        dx = xs[1] - xs[0]
        result = np.sum(intensity(fs)) * dx
    elif len(fs.shape)==2:
        if ys is None: raise ValueError(f"power(): Invalid argument. 'ys' must be specified.")
        dx = xs[1] - xs[0]
        dy = ys[1] - ys[0]
        result = np.sum(intensity(fs), axis=(0,1)) * (dx*dy)
    else:
        raise ValueError(f"power(): Invalid argument. fs.shape={fs.shape}")
    return result

def real_intensity(fs):
    return np.real(fs)**2

def imag_intensity(fs):
    return np.imag(fs)**2

def log_intensity(fs):
    return np.log(intensity(fs))

def log_real_intensity(fs):
    return np.log(np.real(fs)**2)

def log_imag_intensity(fs):
    return np.log(np.imag(fs)**2)

def amplitude(fs):
    return np.abs(fs)

def wrap(ps, period=np.pi*2):
    pmax = + period/2
    pmin = - period/2

    ps_new = ps - ps[0]
    iphases = np.zeros_like(ps, dtype=np.int64)

    i = 1
    while i < ps.shape[0]:
        phase_curr = ps_new[i] + iphases[i]*period
        if phase_curr < pmin:
            iphases[i:] += 1
        elif phase_curr > pmax:
            iphases[i:] -= 1
        i += 1
    ps_new += iphases*period
    return ps_new 

def unwrap(ps, discont=np.pi, period=np.pi*2, amps=None, rel_amp=1e-4, abs_amp=1e0):
    # ps (ndaarray): Phase (nx,) 
    # discont (float): Same as numpy.unwrap(), >0
    # period  (float): Same as numpy.unwrap(), >0
    # amps (ndaarray): Amplitudes (nx,). If specified, neglect the phase where the amplitude is smaller than np.min((abs_amp,rel_amp*np.max(amps)))
    # rel_amp (float): Threshold, in the relative value of amplitude
    # abs_amp (float): Threshold, in the absolute value of amplitude

    if amps is not None:
        assert isinstance(amps, np.ndarray)
        assert amps.shape==ps.shape, f"amps.shape={amps.shape}, ps.shape={ps.shape}"
        assert np.min(amps)>=0e0, f"np.min(amps)={np.min(amps)}"
        rel_amp = float(rel_amp)
        abs_amp = float(abs_amp)    
        threshold = np.min((abs_amp, rel_amp*np.max(amps)))
        print(f"unwrap(): Phase is flattened where amplitude is smaller than {threshold:.3e}. rel_amp={rel_amp}, abs_amp={abs_amp}")

    ndata = ps.shape[0]
    discont = np.abs(discont)
    period = np.abs(period)
    
    iphases = np.zeros_like(ps, dtype=np.int64)
    i = 1
    while i < ndata:
        phase_prev = ps[i-1] + iphases[i-1]*period
        phase_curr = ps[i] + iphases[i]*period
        if phase_curr > phase_prev + discont:
            iphases[i:] -= 1
        elif phase_curr < phase_prev - discont:
            iphases[i:] += 1
        i += 1
    ps_ = ps + iphases*period

    additional_phases = np.zeros_like(ps_, dtype=np.float64)
    if amps is not None:
        processed_prev = False
        i = 1
        while i < ndata:
            if amps[i]<threshold: 
                additional_phases[i:] += ps_[i-1] - ps_[i]
                processed_prev = True
            else: # to keep symmetry 
                if (amps[i] > amps[i-1]) and processed_prev: # below threshold -> above threshold
                    additional_phases[i:] += ps_[i-1] - ps_[i]
                processed_prev = False
            i += 1
    ps_new = ps_ + additional_phases

    return ps_new

def phase(fs, mode="unwrap", zero_at=0, **options):

    allowed_options = {k for k in signature(unwrap).parameters.keys()}
    for k in options.keys():
        if k not in allowed_options: 
            raise ValueError(f"phase(): Invalid argument. key={k}\n  allowed options={allowed_options}")

    ps = np.angle(fs)
    if mode=="unwrap":
        ps = unwrap(ps, amps=amplitude(fs), **options)
    elif mode=="asis":
        pass
    else:
        raise ValueError(f"phase(): Invalid argument. mode={mode}")
    ps -= ps[zero_at]
    return ps

def gauss1d(xs, z, k=None, w0=None, z0=0e0):
    # xs (ndarray): array of x-coordinate (nx,) (mandatory)
    # z  (float)  : z-cordinate of the observation plane (mandatory)
    # k  (float)  : wavenumber (mandatory)
    # w0 (float)  : beam-waist (mandatory)
    # z0 (float)  : z-cordinate where the beam-waist is given (default: 0e0)

    if k is None: raise ValueError(f"gauss1d(): Invalid argument. k={k}")
    if w0 is None: raise ValueError(f"gauss1d(): Invalid argument. w0={w0}")

    if isinstance(z, np.ndarray):
        if len(z.shape)==0:
            z = float(z)
            ndim = 1
        elif len(z.shape)==1:
            ndim = 2
        else:
            raise ValueError(f"gauss1d(): Invalid argument. z={z}")
    else:
        try:
            z = float(z)
            ndim = 1
        except:
            raise ValueError(f"gauss1d(): Invalid argument. z={z}")

    # parameters
    zz0 = (k*w0)**2 / (2e0*k) 
    zfactor = np.sqrt((z-z0)**2 + zz0**2)
    wz = w0 * zfactor / zz0
    Rinv = (z-z0) / zfactor**2

    # field
    if ndim==1:
        factor = np.exp(1j*(k*(z-z0) - np.arctan2(z-z0,zz0))) * (w0/wz)
        fs = np.exp(- xs**2 * (1e0/wz**2 - 1j*k*Rinv/2e0)) * factor 
    else: # ndim==2
        factor = np.exp(1j*(k*(z-z0) - np.arctan2(z-z0,zz0))) * (w0/wz)
        fs = np.exp(- xs[:,np.newaxis]**2 * (1e0/wz[np.newaxis,:]**2 - 1j*k*Rinv[np.newaxis,:]/2e0)) * factor[np.newaxis,:] 
    return fs

def gauss2d(xs, ys, z, k=None, w0x=None, w0y=None, z0x=0.e0, z0y=0.e0):
    fxs = gauss1d(xs, z, k=k, w0=w0x, z0=z0x)
    fys = gauss1d(ys, z, k=k, w0=w0y, z0=z0y)
    return fxs[:, np.newaxis] * fys[np.newaxis, :]
