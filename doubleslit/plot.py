import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as pltcolors
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import ImageGrid
from mpl_toolkits.axes_grid1 import make_axes_locatable
from inspect import signature
from typing import Callable

# local libraries
from .beam import *
from .fft2d import *

def show_images(fig, nrows, ncols, data_list, \
                return_handles=True, commonY=False, tight=True, tight_pad=0.3, noxlabel=False, noxticks=False,\
                normalize_by=None, clim=None, \
                cbar=False, cbar_pad=0.13, cbar_width=7, axes_pad=0.15, cbar_format=None, cticks=None):

    # data_list = [
    #     (xs, ys, fs, settings),
    #     ...
    #     ]

    # definitions
    def expand_data(data):

        xs, ys, fs, settings = data

        assert isinstance(xs, np.ndarray)
        assert isinstance(ys, np.ndarray)
        assert isinstance(fs, np.ndarray)
        assert xs.shape[0]==fs.shape[0], f"xs.shape={xs.shape}, ys.shape={ys.shape}, fs.shape={fs.shape}"
        assert ys.shape[0]==fs.shape[1], f"xs.shape={xs.shape}, ys.shape={ys.shape}, fs.shape={fs.shape}"

        # expand "settings" dictionary
        def extract_base_settings(d):
            assert "func" in settings
            assert "ifswap" in settings
            assert "iftranspose" in settings
            assert isinstance(settings["func"], Callable)
            return d["func"], d["ifswap"], d["iftranspose"]
            # example of "func": {lambda x: x, intensity, np.real, np.imag, real_intensity, imag_intensity, amplitude, phase}

        func, ifswap, iftranspose = extract_base_settings(settings)

        local_options = {
            # default settings
            "aspect_ratio":None,
            "xmag":1e0, 
            "ymag":1e0, 
            "xlim":None, 
            "ylim":None, 
            "xlabel":f"[m]", 
            "ylabel":f"[m]",
            "xticks":None, # [x1,x2,...]
            "yticks":None, # [y1,y2,...]
            }
        for k in local_options.keys():
            if k in settings: local_options[k] = settings[k]

        imshow_options = {k:v for (k, v) in settings.items() if k not in local_options.keys() | {"func", "ifswap", "iftranspose"}}

        return xs, ys, fs, func, ifswap, iftranspose, local_options, imshow_options

    def extract_local_options(d):
        return d["aspect_ratio"], d["xmag"], d["ymag"], d["xlim"], d["ylim"], d["xlabel"], d["ylabel"], d["xticks"], d["yticks"]

    # normalization setting
    if normalize_by is not None:
        if clim is not None: raise ValueError(f"show_images(): Invalid Argument. clim={clim}, normalize_by={normalize_by}")
        _, _, fs, func, _, _, _, _ = expand_data(data_list[normalize_by])
        data = func(fs)
        clim = (np.min(data), np.max(data))

    if not cbar:
        # prepare axes
        gs = plt.GridSpec(nrows, ncols)
        axes = np.array([fig.add_subplot(gs[i]) for i in range(nrows*ncols)])

        if isinstance(axes, (np.ndarray,list,tuple)):
            axes_list = axes
        else:
            axes_list = np.array([axes,])

        assert len(axes_list)==len(data_list), f"{len(axes_list)}, {len(data_list)}"

        canvas_list = axes_list

    else:
        # create grid
        grid = ImageGrid(fig, 111, # as in plt.subplot(111)
                         nrows_ncols=(nrows, ncols),
                         axes_pad=axes_pad,
                         share_all=commonY,
                         cbar_location="right",
                         cbar_mode="single",
                         cbar_size=f"{cbar_width}%",
                         cbar_pad=cbar_pad,
                         )
        canvas_list = grid

    im_list = []
    for i, (ax, data) in enumerate(zip(canvas_list, data_list)):

        xs, ys, fs, func, ifswap, iftranspose, local_options, imshow_options = expand_data(data)
        zs = func(fs)

        if ifswap:
            xs, ys, zs = swap_order(xs), swap_order(ys), swap_order(zs)

        if iftranspose:
            zs = zs.transpose()
            aspect_ratio, xmag, ymag, xlim, ylim, xlabel, ylabel, xticks, yticks = extract_local_options(local_options)
            extent = [np.min(xs)*xmag, np.max(xs)*xmag, np.min(ys)*ymag, np.max(ys)*ymag]
        else:
            aspect_ratio, xmag, ymag, ylim, xlim, ylabel, xlabel, xticks, yticks = extract_local_options(local_options)
            extent = [np.min(ys)*ymag, np.max(ys)*ymag, np.min(xs)*xmag, np.max(xs)*xmag]
        
        if clim is not None:
            imshow_options |= {"norm":pltcolors.Normalize(vmin=clim[0], vmax=clim[1])}

        # imshow()
        im = ax.imshow(zs, extent=extent, **imshow_options)
        im_list.append(im)

        print(f"show_images(): clim[{i}] = {im.get_clim()}")

        # graph appearance
        if aspect_ratio: ax.set_aspect(aspect_ratio)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        if not noxlabel:
            ax.set_xlabel(xlabel, labelpad=2, size=10)
        if i==0:
            ax.set_ylabel(ylabel, labelpad=0, size=10)

        if xticks:
            ax.set_xticks(xticks) 
            ax.set_xticklabels(xticks)
        if yticks:
            ax.set_yticks(yticks) 
            ax.set_yticklabels(yticks)

        if noxticks:
            ax.set_xticks([]) 
            ax.set_xticklabels([])

        if (not cbar) and commonY: 
            if i!=0:
                ax.set_yticks([])
                ax.set_yticklabels([])

    if tight:
        if len(canvas_list)>1:
            plt.tight_layout(pad=tight_pad)

    if cbar:
        if cbar_format:
            grid[-1].cax.colorbar(im, format=cbar_format)
        else:
            grid[-1].cax.colorbar(im)

    if return_handles:
        if cbar:
            return fig, grid
        else:
            return fig, axes
    else:
        return

def plot_list(fig, axes, data_list, nolegend=False):
    
    # data_list = [
    #     (i, xs, ys, settings),
    #     ...
    #     ]

    # Prepare the list of axes
    if isinstance(axes, (np.ndarray,)):
        axes_list = axes
    else:
        axes_list = [axes,]

    for data in data_list:

        i, xs, ys, settings = data

        base_settings = {
            "ifswap":False,
        }

        plot_options = settings.copy()
        for k in base_settings.keys():
            if k in settings.keys():
                base_settings[k] = settings[k]
                del plot_options[k]

        if base_settings["ifswap"]:
            xs, ys = swap_order(xs), swap_order(ys)

        if "label" not in plot_options:
            plot_options |= {"label":" "}

        axes_list[i].plot(xs, ys, **plot_options)

    for ax in axes_list:
        ax.grid()
        if not nolegend: ax.legend()

    return

def plot_amplitude_phase(fig, axes, xs, fs, nolegend=False, **settings):

    kwargs_unwarp = {k for k in signature(unwrap).parameters.keys()}
    kwargs_phase  = {k for k in signature(phase).parameters.keys()}

    phase_options = {}
    plot_options = {}
    unit = "rad"
    for k, v in settings.items():
        if k =="ifswap":
            plot_options |= {"ifswap":settings["ifswap"]}
        elif k =="unit":
            unit = settings["unit"]
        elif k in kwargs_unwarp | kwargs_phase:
            phase_options |= {k: v}
        else:
            plot_options |= {k: v}
            # raise ValueError(f"plot_amplitude_phase(): Invalid argument. key={k}")
 
    match unit:
        case "rad":
            factor = 1e0
            ylabel = "[rad]"
        case "deg":
            factor = 180e0 / np.p
            ylabel = "[deg]"
        case "pi":
            factor = 1e0 / np.pi
            ylabel = "[pi]"
        case _:
            raise ValueError(f"plot_amplitude_phase(): Invalid argument. unit={unit}")

    data_list = [
        (0, xs, amplitude(fs), plot_options),
        (1, xs, phase(fs, **phase_options)*factor, plot_options),
        ]
    plot_list(fig, axes, data_list, nolegend=nolegend)

    axes[0].set_ylabel("[a.u.]")
    axes[1].set_ylabel(ylabel)

    return

def plot_amplitude_phase_2d(fig, axes, xs, ys, fs, axis='x', index=None, nolegend=False, **settings):

    assert isinstance(xs, np.ndarray)
    assert isinstance(ys, np.ndarray)
    assert isinstance(fs, np.ndarray)
    assert xs.shape[0]==fs.shape[0]
    assert ys.shape[0]==fs.shape[1]
    assert axis in {'x','y'}, f"plot_amplitude_phase_2d(): Invalid argument. axis={axis}"

    if index is not None: 
        index = int(index)
    else:
        if axis=='x':
            index = 0 # ny//2
        elif axis=='y':
            index = 0 # nx//2

    if axis=='x':
        fs_ = fs[:,index]
    elif axis=='y':
        fs_ = fs[index,:]

    plot_amplitude_phase(fig, axes, xs, fs_, **settings)
    return
    
def set_xlim(axes, xlim, ind=None):

    if isinstance(axes, (np.ndarray,)):
        axes_list = axes
    else:
        axes_list = [axes,]

    if ind is None: ind = range(len(axes_list))

    for i, axes in enumerate(axes_list):
        if i in ind: axes.set_xlim(xlim)
    return

def set_ylim(axes, ylim, ind=None):

    if isinstance(axes, (np.ndarray,)):
        axes_list = axes
    else:
        axes_list = [axes,]

    if ind is None: ind = range(len(axes_list))

    for i, axes in enumerate(axes_list):
        if i in ind: axes.set_ylim(ylim)
    return