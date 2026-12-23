# -*- coding: utf-8 -*-
"""
Created on Mon Mar 10 11:15:40 2025

@author: lloyd

============================================================================
MODULE OVERVIEW
============================================================================
This module is a toolkit for analyzing and plotting time-resolved
angle-resolved photoemission spectroscopy (tr-ARPES) data.

Data is expected as an `xarray.DataArray` (commonly named `I` or `I_res`
throughout this file) with some subset of the following dimensions:
    - "E"      : photoelectron kinetic / binding energy (eV)
    - "kx","ky": in-plane momentum components (1/Angstrom), OR
    - "angle","tilt": raw analyzer emission angles (deg), used for data
                       that has not yet been converted to momentum space
    - "delay"  : pump-probe time delay (fs or ps), present only for
                 time-resolved (pump-probe) datasets

The functions below are grouped into four broad categories:

    1. DATA MANIPULATION  - slicing/integrating the raw xarray data into
       lower-dimensional "frames" (momentum maps, energy-momentum cuts,
       energy distribution curves (EDCs), time traces, arbitrary k-space
       line cuts, etc.)

    2. PLOTTING - convenience wrappers that take the frames produced above
       and render them as matplotlib figures with consistent, publication
       style formatting (labels, tick spacing, colormaps, aspect ratios).

    3. FITTING - simple physics-motivated fit functions (Gaussian rise,
       mono-/bi-exponential decay, IRF convolution) plus helpers to run
       `scipy.optimize.curve_fit` and pretty-print the results.

    4. FOURIER / MOMENTUM-SPACE ANALYSIS - windowing and 2D FFT of a
       momentum map to obtain the real-space wavefunction (used e.g. to
       estimate exciton/wavefunction radii from k-space data), plus a
       couple of custom colormaps used throughout the plotting functions.

Most functions accept a large number of optional `**kwargs` that control
cosmetic aspects of the resulting plot (colormap, intensity scale,
font size, axis limits, etc.) rather than the underlying physics/maths,
so those are documented briefly rather than exhaustively.
============================================================================
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as col
from matplotlib.ticker import AutoLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.patches import Polygon
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import LogNorm
import xarray as xr
from scipy.special import erf
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve
from scipy import signal
from scipy.fft import fft, fftshift
import numpy as np
from scipy.interpolate import RegularGridInterpolator

#%% ==========================================================================
# SECTION 1: DATA MANIPULATION
# Functions that slice/integrate the raw xarray dataset into lower
# dimensional "frames" for plotting or fitting.
# =============================================================================

def get_data_chunks(I, neg_times, t0, ax_delay_offset):
    """
    Split a 4D dataset into "negative delay" (pre-time-zero) and
    "positive delay" (post-time-zero) chunks, and sum each along the
    delay axis.

    This is typically used to compare pump-probe spectra averaged over
    negative delays (i.e. before pump-probe overlap, used as a static/
    "ground state" reference) against spectra averaged over positive
    delays (i.e. after excitation).

    Parameters
    ----------
    I : array-like, shape (..., ..., ..., n_delay)
        4D intensity array whose last axis is delay.
    neg_times : (float, float)
        (start, end) bounds used to find the negative-delay window in
        `ax_delay_offset` (nearest-index lookup, NOT a value-based slice).
    t0 : int
        Index of time-zero along the delay axis; positive-delay chunk is
        taken from `t0+1` to the end.
    ax_delay_offset : array-like
        1D array of delay-axis values, used only to look up the indices
        corresponding to `neg_times`.

    Returns
    -------
    I_sum : array
        Full dataset summed over the entire delay axis.
    I_pos, I_pos_sum : array
        Raw and averaged ("/pos_length") positive-delay chunk.
    I_neg, I_neg_sum : array
        Raw and averaged ("/neg_length") negative-delay chunk.

    Notes
    -----
    Only implemented for `I.ndim > 3`; for 3D (non-delay-resolved) input
    the function currently returns `None` (no `return` statement is hit
    in that branch) — kept as-is from the original implementation.
    """
    if I.ndim > 3:
        tnf1 = (np.abs(ax_delay_offset - neg_times[0])).argmin()
        tnf2 = (np.abs(ax_delay_offset - neg_times[1])).argmin()

        I_neg = I[:,:,:,tnf1:tnf2+1] #Sum over delay/polarization/theta...
        neg_length = I_neg.shape[3]
        I_neg = I_neg
        I_neg_sum = I_neg.sum(axis=(3))/neg_length
    
        I_pos = I[:,:,:,t0+1:]
        pos_length = I_pos.shape[3]
        I_pos = I_pos #Sum over delay/polarization/theta...
        I_pos_sum = I_pos.sum(axis=(3))/pos_length
    
        I_sum = I[:,:,:,:].sum(axis=(3))
        
        return I_sum, I_pos, I_pos_sum, I_neg, I_neg_sum

    else:
        I_neg = I[:,:,:] #Sum over delay/polarization/theta...
        I_pos = I[:,:,:]
        I_sum = I
        # NOTE: no return here for the 3D branch (behaviour preserved as-is)

def get_momentum_map(I_res, E, E_int, delay=None, delay_int=None, **kwargs):
    """
    Extract a constant-energy (kx, ky) momentum map, optionally averaged
    over a delay window and/or background-subtracted using a negative
    (pre-time-zero) delay window.

    Parameters
    ----------
    I_res : xr.DataArray
        Data with an "E" dimension, plus "kx"/"ky" (and optionally
        "delay").
    E : float
        Center energy of the integration window (eV).
    E_int : float
        Full width of the energy integration window (eV); the slice used
        is [E - E_int/2, E + E_int/2].
    delay, delay_int : float, optional
        Center and full width of an optional delay integration window.
        If either is None, the map is averaged over the ENTIRE delay
        axis instead.

    Keyword Args
    ------------
    norm : bool, default False
        If True, normalize the resulting frame by its own max value.
    subtract_neg : bool, default False
        If True, subtract a momentum map computed from `neg_delays`
        window (used as background / pre-time-zero reference).
    neg_delays : (float, float), default [-200, -100]
        Delay window used for the negative-delay background reference.

    Returns
    -------
    xr.DataArray
        2D (ky, kx) [note the .T transpose] momentum map.
    """
    norm = kwargs.get("norm", False)
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])

    d1, d2 = neg_delays[0], neg_delays[1]

    # Integrate over energy window
    I_E = I_res.loc[{"E":slice(E - E_int / 2, E + E_int / 2)}].mean(dim="E")

    if "delay" in I_res.dims:
        if delay is not None and delay_int is not None:
            # Integrate over a delay window
            frame = I_E.loc[{"delay":slice(delay - delay_int / 2, delay + delay_int / 2)}].mean(dim="delay").T
            neg_frame = I_E.loc[{"delay":slice(d1, d2)}].mean(dim="delay").T

            if subtract_neg is True:
                frame = frame - neg_frame
        else:
            # No delay specified: average over entire delay axis
            frame = I_E.mean(dim="delay").T
    else:
        frame = I_E.T

    if norm is True:
        frame = frame / np.abs(frame).max()
    else:
        frame = frame
        
    return frame

def get_kx_E_frame(I_res, ky, ky_int, delay=None, delay_int=None, **kwargs):
    """
    Extract an (E, kx) energy-momentum "cut" at a fixed ky (or "angle",
    for un-converted data), optionally delay-integrated and/or
    background-subtracted.

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain "ky" (momentum-converted data) or "angle" (raw
        analyzer data, in which case no ky-slicing is performed).
    ky, ky_int : float
        Center and full width of the ky integration window.
    delay, delay_int : float, optional
        Delay integration window; if omitted, averages over all delays.

    Keyword Args
    ------------
    subtract_neg : bool, default False
        Subtract a negative-delay ("neg_delays") reference frame.
    neg_delays : (float, float), default [-200, -100]
    E_enhance : float, optional
        If given, passed to `enhance_features` to independently
        normalize/contrast-enhance the region above/below this energy.

    Returns
    -------
    xr.DataArray
        2D (E, kx) frame.
    """
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    E_enhance = kwargs.get("E_enhance", None)

    d1, d2 = neg_delays[0], neg_delays[1]

    if "ky" in I_res.dims:
        I_ky = I_res.loc[{"ky":slice(ky-ky_int/2, ky+ky_int/2)}].mean(dim="ky")
    elif "angle" in I_res.dims:
        I_ky = I_res

    if "delay" in I_res.dims:
        if delay is not None and delay_int is not None:
            # Integrate over a delay window
            frame = I_ky.loc[{"delay":slice(delay - delay_int / 2, delay + delay_int / 2)}].mean(dim="delay")
        else:
            # No delay specified: average over entire delay axis
            frame = I_ky.mean(dim="delay")

        if subtract_neg is True:
            frame = frame - I_ky.loc[{"delay":slice(d1,d2)}].mean(dim="delay")

    else:
        frame = I_ky

    if E_enhance is not None:
        frame = enhance_features(frame, E_enhance, factor = 0, norm = True)

    return frame

def get_ky_E_frame(I_res, kx, kx_int, delay=None, delay_int=None, **kwargs):
    """
    Extract an (E, ky) energy-momentum "cut" at a fixed kx (mirror
    counterpart of `get_kx_E_frame`; see that function's docstring for
    parameter/behaviour details).

    Note: for "angle"-only data, this uses `angle` as a stand-in for
    `kx` (i.e. slices `angle` around the given `kx`/`kx_int` values)
    rather than skipping the slice entirely, unlike `get_kx_E_frame`.
    """
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    E_enhance = kwargs.get("E_enhance", None)

    d1, d2 = neg_delays[0], neg_delays[1]

    if "ky" in I_res.dims:
        I_kx = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2)}].mean(dim="kx")
    elif "angle" in I_res.dims:
        I_kx = I_res.loc[{"angle":slice(kx-kx_int/2, kx+kx_int/2)}]

    if "delay" in I_res.dims:
        if delay is not None and delay_int is not None:
            # Integrate over a delay window
            frame = I_kx.loc[{"delay":slice(delay - delay_int / 2, delay + delay_int / 2)}].mean(dim="delay")
        else:
            # No delay specified: average over entire delay axis
            frame = I_kx.mean(dim="delay")
        
        if subtract_neg is True:
            frame = frame - I_kx.loc[{"delay":slice(d1,d2)}].mean(dim="delay")
    
    else:
        frame = I_kx

    if E_enhance is not None:
        frame = enhance_features(frame, E_enhance, factor = 0, norm = True)

    return frame

def get_waterfall(I_res, kx, kx_int, ky=None, ky_int=None, **kwargs):
    """
    Extract a momentum-integrated (E, delay) "waterfall" frame: intensity
    integrated over a (kx, ky) box [or a single "angle" window] as a
    function of energy and pump-probe delay.

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain "delay" and "E", plus either ("kx","ky") or "angle".
    kx, kx_int : float
        Center/width of the kx window (or, if data uses "angle" instead
        of kx/ky, the center/width of the angle window).
    ky, ky_int : float, optional
        Center/width of the ky window (ignored for "angle" data).

    Keyword Args
    ------------
    subtract_neg : bool, default False
        Subtract the mean of the `neg_delays` window from every delay
        slice (i.e. produce a pump-induced-change waterfall).
    neg_delays : (float, float), default [-250, -100]
    cmap, scale, xlabel, ylabel, fontsize, figsize, energy_limits :
        Cosmetic kwargs consumed elsewhere by `plot_waterfall`; accepted
        here too (via kwargs.get) but largely unused within this
        function itself besides `cmap`/`scale` defaults being resolved.
    E_enhance : float, optional
        If given, contrast-enhance data above/below this energy via
        `enhance_features`.

    Returns
    -------
    xr.DataArray
        2D (E, delay) frame (or (delay, E) depending on xarray's default
        dimension ordering after `.mean`).
    """
    has_delay = "delay" in I_res.dims
    subtract_neg = kwargs.get("subtract_neg", False)

    if subtract_neg is True : 
    
        cmap = kwargs.get("cmap", cmap_LTL2)
        scale = kwargs.get("scale", [-1, 1])
    else:
        cmap = kwargs.get("cmap", cmap_LTL)
        scale = kwargs.get("scale", [0, 1])

    xlabel = kwargs.get("xlabel", 'Delay, ps')
    ylabel = kwargs.get("ylabel", 'Intensity')
    fontsize = kwargs.get("fontsize", 14)
    figsize = kwargs.get("figsize", (10, 6))
    energy_limits=kwargs.get("energy_limits", (-1,I_res.E.values.max()))
    neg_delays = kwargs.get("neg_delays", [-250, -100])
    E_enhance = kwargs.get("E_enhance", None)

    d1, d2 = neg_delays[0], neg_delays[1]

    #cmap = kwargs.get("cmap", "viridis")

    if "angle" in I_res.dims:
        angle = kx
        angle_int = kx_int
        frame = I_res.loc[{"angle":slice(angle-angle_int/2, angle+angle_int/2)}].mean(dim=("angle"))
    else:

        frame = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2)}].mean(dim=("kx","ky"))

    if subtract_neg is True : 
        frame = frame - frame.loc[{"delay":slice(d1,d2)}].mean(dim='delay')

    if E_enhance is not None:
        frame = enhance_features(frame, E_enhance, factor = 0, norm = True)
    #else:
        #frame = enhance_features(frame, energy_limits[0], factor = 0, norm = True)

    return frame

def get_k_cut(I, k_start, k_end, **kwargs):
    """
    Extract an E vs k slice along an arbitrary straight line in kx-ky
    space, by interpolating the 3D (kx, ky, E) volume onto a line
    (with finite perpendicular width `w`, averaged for noise reduction).

    Parameters:
    - I: xarray.DataArray with dims ('kx', 'ky', 'energy')
    - k_start: (kx0, ky0) tuple — start point in k-space
    - k_end: (kx1, ky1) tuple — end point in k-space
    - num_k: number of points along the k-space cut

    Keyword Args
    ------------
    delay, delay_int : float, optional
        Delay integration window; if omitted, averages over all delays
        (only relevant if `I` has a "delay" dimension).
    n : int, default 100
        Number of sample points along the cut (`num_k`).
    w : float, default 0.2
        Perpendicular width (in k-space units) over which each point
        along the cut is averaged, to reduce noise / capture finite
        angular resolution. Sampled with 20 offsets across the width.

    Returns:
    - I_cut: 2D array of shape (len(E), num_k)
    - k_vals: 1D array of k-distance along the cut
    - E_vals: 1D array of energies

    (Function actually returns a single `xr.DataArray` named "arb. k_cut"
    with dims ("E", "k") bundling I_cut, k_vals and E_vals together —
    see `Returns` in the code body.)
    """
    delay = kwargs.get("delay", None)
    delay_int = kwargs.get("delay_int", None)

    n = kwargs.get("n", 100)
    w = kwargs.get("w", 0.2)

    num_k = n
    
    if "delay" in I.dims:
        if delay is not None and delay_int is not None:
            # Integrate over a delay window
            I = I.loc[{"delay":slice(delay - delay_int / 2, delay + delay_int / 2)}].mean(dim="delay")
        else:
            # No delay specified: average over entire delay axis
            I = I.mean(dim="delay")
    else:
        I = I
                    
    # Coordinate arrays
    kx_vals = I.kx.values
    ky_vals = I.ky.values
    E_vals = I.E.values

    # Create k-space cut line
    # Define the main k-line
    k_start, k_end = np.array(k_start), np.array(k_end)
    k_line = np.linspace(k_start, k_end, num_k)
    kx_line, ky_line = k_line[:, 0], k_line[:, 1]

    # Unit vectors
    d_vec = (k_end - k_start)
    d_vec /= np.linalg.norm(d_vec)
    n_vec = np.array([-d_vec[1], d_vec[0]])  # perpendicular unit vector

    # Interpolator: trilinear interpolation over the (kx, ky, E) volume
    interp = RegularGridInterpolator(
        (kx_vals, ky_vals, E_vals),
        I.transpose('kx', 'ky', 'E').values,
        bounds_error=False,
        fill_value=np.nan
    )

    # Precompute width offsets (sample points spread perpendicular to
    # the cut direction, used to average across width `w`)
    if w > 0:
        w_offsets = np.linspace(-w/2, w/2, 20)
    else:
        w_offsets = np.array([0.0])

    # Prepare all sampling points
    I_cut = np.zeros((len(E_vals), num_k))
    for i, (kx_i, ky_i) in enumerate(zip(kx_line, ky_line)):
        # Offset coordinates across the perpendicular direction
        kx_offsets = kx_i + n_vec[0] * w_offsets
        ky_offsets = ky_i + n_vec[1] * w_offsets

        # Build grid for each offset and energy
        kx_grid = np.repeat(kx_offsets[:, None], len(E_vals), axis=1)
        ky_grid = np.repeat(ky_offsets[:, None], len(E_vals), axis=1)
        E_grid = np.tile(E_vals[None, :], (len(w_offsets), 1))

        pts = np.column_stack([kx_grid.ravel(), ky_grid.ravel(), E_grid.ravel()])
        vals = interp(pts).reshape(len(w_offsets), len(E_vals))
        # Average across the perpendicular width for this point on the cut
        I_cut[:, i] = np.nanmean(vals, axis=0)

    # For each point along the k-line, extract the I(E) spectrum
    #I_cut = []
    #for kx_i, ky_i in zip(kx_line, ky_line):
    #    pts = np.column_stack([np.full_like(E_vals, kx_i),
    #                           np.full_like(E_vals, ky_i),
    #                           E_vals])
    #    spectrum = interp(pts)
    #    I_cut.append(spectrum)
    #I_cut = np.array(I_cut).T  # shape: (energy, k_index)

    # Compute 1D distance along cut
    dk = np.linalg.norm(k_end - k_start)
    k_vals = np.linspace(0, dk, num_k)

    k_frame = xr.DataArray(
        I_cut,
        dims=("E", "k"),
        coords={"E": E_vals, "k": k_vals},
        name="arb. k_cut"
    )

    return k_frame

# Function for Extracting time Traces
def get_time_trace(I_res, E, E_int, k, k_int, norm_trace = False, **kwargs):
    """
    Extract a 1D pump-probe time trace: intensity integrated over an
    energy window and a momentum (or angle) window, as a function of
    delay.

    Parameters
    ----------
    I_res : xr.DataArray
        Must have "delay" and "E", plus either "angle" or ("kx","ky").
    E, E_int : float
        Center and full width of the energy integration window.
    k, k_int : float or tuple
        For "angle" data: single `angle` value and width.
        For ("kx","ky") data: tuples `(kx, ky)` and `(kx_int, ky_int)`.
    norm_trace : bool or float, default False
        - True: normalize the trace by its own max value.
        - False: leave the trace unnormalized.
        - a number: divide the trace by that number instead.

    Keyword Args
    ------------
    subtract_neg : bool, default False
        Subtract the mean of the `neg_delays` window (used as a
        pre-time-zero baseline) from the whole trace.
    neg_delays : (float, float), default [-200, -100]

    Returns
    -------
    xr.DataArray
        1D trace along "delay".

    Raises
    ------
    ValueError
        If `I_res` has neither "angle" nor both "kx" and "ky".
    """
    # At the top of your function
    #if isinstance(k, (int, float)):
    #    k = (k,)
    #if isinstance(k_int, (int, float)):
     #   k_int = (k_int,)

    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])

    d1, d2 = neg_delays[0], neg_delays[1]
    
    if "angle" in I_res.dims:
        #(angle,) = k
        #(angle_int,) = k_int
        angle, angle_int = k, k_int
        trace = I_res.loc[{"E":slice(E-E_int/2, E+E_int/2), "angle":slice(angle-angle_int/2, angle+angle_int/2)}].mean(dim=("angle", "E"))
    
    elif "kx" in I_res.dims and "ky" in I_res.dims:
        (kx, ky) = k
        (kx_int, ky_int) = k_int
        trace = I_res.loc[{"E":slice(E-E_int/2, E+E_int/2), "kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2)}].mean(dim=("kx", "ky", "E"))
    
    else:
        raise ValueError("Data must contain either ('angle') or ('kx', 'ky') dimensions.")

    if subtract_neg is True : 
        trace = trace - np.mean(trace.loc[{"delay":slice(d1,d2)}])
    
    if norm_trace is True : 
        trace = trace/np.max(trace)
    elif norm_trace is False:
        trace = trace
    else:
        # norm_trace given as an explicit numeric normalization factor
        trace = trace/norm_trace

    return trace

def get_edc(I_res, k, k_int, **kwargs):
    """
    Extract an Energy Distribution Curve (EDC): intensity vs energy,
    integrated over a momentum (kx,ky) or angle/(angle,tilt) window and
    (if present) a delay window.

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain "E" plus ("kx","ky") or "angle" (optionally "tilt").
    k, k_int : tuple or float
        Momentum/angle center(s) and width(s); shape depends on which
        dims are present (see `get_time_trace` for the analogous pattern).

    Keyword Args
    ------------
    delay : float, default 500
        Center of the delay integration window (only used if "delay" in
        dims).
    delay_int : float, default 1000
        Width of the delay integration window.
    subtract_neg : bool, default False
        If True, subtract an EDC computed over `neg_delays` (a
        pre-time-zero baseline) from the delay-selected EDC.
    neg_delays : (float, float), default [-200, -100]
    norm_trace : bool, default False
        If True, normalize the resulting EDC by its own max.
    E_enhance : float, optional
        If given, contrast-enhance data above/below this energy via
        `enhance_features`.

    Returns
    -------
    xr.DataArray
        1D EDC along "E".
    """
    delay = kwargs.get("delay", 500)
    delay_int = kwargs.get("delay_int", 1000)

    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    norm_trace = kwargs.get("norm_trace", False)
    E_enhance = kwargs.get("E_enhance", None)

    if "kx" in I_res.dims and "ky" in I_res.dims:
        (kx, ky) = k
        (kx_int, ky_int) = k_int

        if I_res.ndim > 3:    
            edc_all = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2)}].mean(dim=("kx", "ky"))

            if subtract_neg is True:
                edc_neg = edc_all.loc[{"delay":slice(neg_delays[0],neg_delays[1])}].mean(dim="delay")
                edc_sel = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2), "delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim=("kx", "ky", "delay"))
                edc = edc_sel - edc_neg
            else:
                edc = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2), "delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim=("kx", "ky", "delay"))

        else:
            # 3D data (kx, ky, E) with no delay axis
            edc = I_res.loc[{"kx":slice(kx-kx_int/2, kx+kx_int/2), "ky":slice(ky-ky_int/2, ky+ky_int/2)}].mean(dim=("kx", "ky"))

    elif "angle" in I_res.dims:
        #(angle,) = k
        #(angle_int,) = k_int
        if "tilt" in I_res.dims:
            (angle, tilt), (angle_int, tilt_int) = k, k_int
            edc_all = I_res.loc[{"tilt":slice(tilt-tilt_int/2, tilt+tilt_int/2), "angle":slice(angle-angle_int/2, angle+angle_int/2)}].mean(dim=("angle", "tilt"))
        else:
            angle, angle_int = k, k_int
            edc_all = I_res.loc[{"angle":slice(angle-angle_int/2, angle+angle_int/2)}].mean(dim="angle")

        if subtract_neg is True:
            edc_neg = edc_all.loc[{"delay":slice(neg_delays[0],neg_delays[1])}].mean(dim="delay")
            edc_sel = edc_all.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim="delay")
            edc = edc_sel - edc_neg
        elif subtract_neg is False and "delay" in I_res.dims:
            edc = edc_all.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim="delay")
        elif "delay" not in I_res.dims:
            edc = edc_all

    if E_enhance is not None:    
        edc = enhance_features(edc, E_enhance, factor = 0, norm = True)
        
    if norm_trace is True:
        edc = edc/np.max(edc)

    return edc

def enhance_features(I_res, Ein, factor, norm):
    """
    Independently rescale the data above and below a given energy `Ein`,
    then re-concatenate. Useful for visually enhancing weak features
    (e.g. excited-state / conduction-band signal) that would otherwise
    be washed out by a much stronger valence-band peak in the same
    color scale.

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain an "E" dimension.
    Ein : float
        Energy that splits the data into a lower region [Emin, Ein] and
        an upper region [Ein, Emax].
    factor : (float, float)
        If `norm` is False, the divisors used for the lower and upper
        regions respectively (I1/factor[0], I2/factor[1]).
    norm : bool
        If True, ignore `factor` and instead normalize each region
        independently by its own max value.

    Returns
    -------
    xr.DataArray
        Concatenation of the two independently-scaled regions along "E".
    """
    I1 = I_res.loc[{"E":slice(I_res.E.values.min(),Ein)}]
    I2 = I_res.loc[{"E":slice(Ein,I_res.E.values.max())}]

    if norm is True:
        I1 = I1/np.max(I1)
        I2 = I2/np.max(I2)
    else:
        I1 = I1/factor[0]
        I2 = I2/factor[1]
        
    I3 = xr.concat([I1, I2], dim = "E")
    
    return I3

def find_E0(edc, energy_window, p0, fig, ax):
    """
    Fit a single Gaussian to an EDC (typically to locate the valence
    band maximum, E_VBM) within a given energy window, and plot the
    data + fit on `ax[1]`.

    Parameters
    ----------
    edc : xr.DataArray
        1D EDC along "E" (e.g. from `get_edc`).
    energy_window : (float, float)
        (e1, e2) energy bounds used for the fit.
    p0 : list
        Initial guess [amp, center, width (stddev), offset] for
        `curve_fit`.
    fig, ax : matplotlib Figure, array of Axes
        `ax[1]` is used for plotting the data and fit.

    Side Effects
    ------------
    - Formats `ax[1]` (labels, limits) and plots data + Gaussian fit.
    - Prints the fitted peak center (E_VBM) and its uncertainty.

    Notes
    -----
    Fit bounds are hard-coded:
        amp in [0.5, 1.5], center in [-0.155, 0.75],
        width in [0, 1.5], offset in [0, 0.5]
    If the fit fails (ValueError from `curve_fit`), `popt`/`pcov` are set
    to all-zero fallback values and 'oops!' is printed.
    """
    def gaussian(x, amp_1, mean_1, stddev_1, offset):
        
        g1 = amp_1 * np.exp(-0.5*((x - mean_1) / stddev_1)**2)+offset
        
        return g1
    
    #plt.legend(frameon = False)
    ax[1].set_xlim([-1, 1]) 
    #ax[1].set_ylim([0, 1.1])
    ax[1].set_xlabel('E - E$_{{VBM}}$, eV')
    ax[1].set_ylabel('Norm. Int.')
    #ax[1].axvline(0, color = 'black', linestyle = 'dashed', linewidth = 0.5)
    #ax[1].set_yscale('log')
    #plt.ax[1].gca().set_aspect(2)
    
    ##### VBM #########
    #e1 = -.15
    #e2 = 0.6
    #    p0 = [1, .02, 0.17, 0] # Fitting params initial guess [amp, center, width, offset]
    bnds = ((0.5, -.155, 0.0, 0), (1.5, 0.75, 1.5, .5))  # (lower, upper) bounds for [amp, center, width, offset]

    e1, e2 = energy_window[0], energy_window[1]    
    try:
        popt, pcov = curve_fit(gaussian, edc.loc[{"E":slice(e1,e2)}].E.values, edc.loc[{"E":slice(e1,e2)}].values, p0, method=None, bounds = bnds)
    except ValueError:
        popt = [0, 0, 0, 0]
        pcov = [0, 0, 0, 0]
        print('oops!')
        
    perr = np.sqrt(np.diag(pcov))
            
    vb_fit = gaussian(edc.E, *popt)
    ax[1].plot(edc.E, edc, color = 'black', label = 'Data')
    ax[1].plot(edc.E, vb_fit, linestyle = 'dashed', color = 'red', label = 'Fit')
    ax[1].legend(frameon=False, loc = 'upper left', fontsize = 11)
    print(fr'E_VBM = {popt[1]:.3f} +- {perr[1]:.3f} eV')
    
def find_t0(trace_ex, delay_limits, fig=None, ax=None, **kwargs):
    """
    Fit an error-function ("erf") rise to a time trace to determine the
    pump-probe time-zero (t0) and the effective rise time (tau, related
    to the instrument response function width).

    Parameters
    ----------
    trace_ex : xr.DataArray
        1D time trace along "delay" (e.g. from `get_time_trace`).
    delay_limits : (float, float)
        Delay range over which to perform the fit.
    fig, ax : matplotlib Figure, array of Axes, optional
        If provided, `ax[1]` is used to plot data + fit.

    Keyword Args
    ------------
    norm : bool, default False
        If True, normalize `trace_ex` by its own max before fitting.

    Returns
    -------
    popt : ndarray
        Fitted [t0, tau].
    perr : ndarray
        1-sigma uncertainties on [t0, tau].
    rise_fit_xr : xr.DataArray
        The fitted rise curve evaluated on a 50-point delay grid spanning
        `delay_limits`.

    Side Effects
    ------------
    Prints the fitted t0 and rise width with uncertainties. If `fig` is
    given, plots data and fit on `ax[1]`.
    """
    norm = kwargs.get("norm", False)

    def rise_erf(t, t0, tau):
        r = 0.5 * (1 + erf((t - t0) / (tau)))
        return r
            
    p0 = [50, 45]
    #delay_limits = [-200,60]

    delay_axis = trace_ex.loc[{"delay":slice(delay_limits[0],delay_limits[1])}].delay.values
    delay_trace = trace_ex.loc[{"delay":slice(delay_limits[0],delay_limits[1])}].values
    
    if norm is True:
        delay_trace = delay_trace/np.max(delay_trace)

    popt, pcov = curve_fit(rise_erf, delay_axis, delay_trace, p0, method="lm")

    perr = np.sqrt(np.diag(pcov))
    
    rise_fit = rise_erf(np.linspace(delay_limits[0],delay_limits[1], 50), *popt)

    rise_fit_xr = xr.DataArray(
        rise_fit,
        dims=("delay"),
        coords={"delay": np.linspace(delay_limits[0],delay_limits[1], 50)},
        name="rise_fit"
    )

    if fig is not None:
        
        ax[1].plot(trace_ex.delay, trace_ex, 'ko',label='Data')
        ax[1].plot(np.linspace(delay_limits[0],delay_limits[1],50), rise_fit, 'red',label='Fit')
        #ax[1].plot(I_res.delay, rise, 'red')
        ax[1].set_xlabel('Delay, fs')
        ax[1].set_ylabel('Norm. Int.')
        ax[1].axvline(0, color = 'grey', linestyle = 'dashed')
        
        ax[1].set_xlim([trace_ex.delay.values[1], 150]) 
        ax[1].set_ylim(-.1,1.05)
        #ax[1].axvline(30)
        ax[1].legend(frameon=False)

    print(fr't0 = {popt[0]:.1f} +/- {perr[0]:.1f} fs')
    print(fr'width = {popt[1]:.1f} +/- {perr[1]:.1f} fs')
    
    return popt, perr, rise_fit_xr

#%% ==========================================================================
# SECTION 2: PLOTTING
# Convenience wrappers that take the "frames" produced by Section 1 and
# render them as formatted matplotlib figures (consistent labels, tick
# spacing, colormap/scale conventions, and aspect ratios).
# =============================================================================

def save_figure(fig, name, image_format):
    """
    Save a matplotlib figure to disk with tight bounding box.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    name : str
        Output filename WITHOUT extension.
    image_format : str
        File format/extension (e.g. 'png', 'pdf', 'svg').
    """
    fig.savefig(name + '.'+ image_format, bbox_inches='tight', format=image_format)
    print('Figure Saved!')

def plot_edc(I, k, k_int, fig=None, ax=None, **kwargs):
    """
    Plot a single Energy Distribution Curve (EDC) using `get_edc`, with
    standardized axis formatting.

    Parameters
    ----------
    I : xr.DataArray
        Passed straight to `get_edc`.
    k, k_int : see `get_edc`.
    fig, ax : optional matplotlib Figure/Axes; created if not given.

    Keyword Args
    ------------
    (passed through to `get_edc`, plus:)
    fontsize : int, default 12
    color : str, default 'black'
    E_enhance : float, optional
        If given, also draws a dashed vertical line at this energy.

    Returns
    -------
    fig, ax, tr, E_enhance_line
        `tr` is the xarray-plot line handle; `E_enhance_line` is the
        axvline handle (drawn at -10 eV, i.e. off-plot, if E_enhance is
        None).
    """
    fontsize = kwargs.get("fontsize", 12)
    norm_trace = kwargs.get("norm_trace", False)
    color = kwargs.get("color", 'black')
    subtract_neg = kwargs.get("subtract_neg", False)
    delay = kwargs.get("delay", 500)
    delay_int = kwargs.get("delay_int", 1000)
    E_enhance = kwargs.get("E_enhance", None)
    norm_trace = kwargs.get("norm_trace", False)

    if ax is None or fig is None:
        fig, ax = plt.subplots(figsize=(4,2))
        #ax = ax.flatten()
    #else:
        #ax = np.ravel(ax)
    
    edc = get_edc(I, k ,k_int, **kwargs)

    tr = edc.plot(ax=ax, color = color)

    # Formatting
    ax.set_xlabel('Energy, eV', fontsize=fontsize)
    ax.set_ylabel('Int.' , fontsize=fontsize)
    
    ax.xaxis.reset_ticks()
    ax.yaxis.reset_ticks()

    ax.set_xticks(np.arange(-5,4.5,0.5))
    
    for label in ax.xaxis.get_ticklabels():
        label.set_visible(True)

    # Show only every other x tick label to reduce clutter
    for label in ax.xaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    
    ax.set_yticks(np.arange(-1,1.5,0.25))
    # Show only every other y tick label
    for label in ax.yaxis.get_ticklabels()[1::2]:
        label.set_visible(False)

    if subtract_neg is True:
        ax.set_ylim(-0.1, 1.1)
    else:
        ax.set_ylim(0, 1.1)

    ax.tick_params(axis='both', labelsize=fontsize-1)    
    ax.set_xlim(I.E.values[0], I.E.values[-1])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    if E_enhance is not None:    
        E_enhance_line = ax.axvline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)
    else:
        E_enhance_line = ax.axvline(-10, linestyle = 'dashed', color = 'black', linewidth = 1)

    fig.tight_layout()

    return fig, ax, tr, E_enhance_line

def plot_momentum_maps(I, E, E_int, delays=None, delay_int=None, fig=None, ax=None, **kwargs):
    """
    Plot one or more constant-energy momentum maps (kx vs ky), one panel
    per (energy, delay) pair, using `get_momentum_map`.

    Parameters:
    - I: xarray dataset (e.g. I_diff or I_res).
    - E: list of energies.
    - E_int: total energy integration width (float).
    - delays: list of delays (same length as E). Ignored if no 'delay' in data.
    - delay_int: integration window for delays (float). Ignored if no 'delay' in data.

    If `E` and `delays` have different lengths, the shorter one is
    resized (`np.resize`, i.e. cyclically repeated) to match the longer.

    Optional kwargs:
    - fig: matplotlib figure object (optional).
    - ax: array of axes (optional). If not provided, subplots are created.
    - cmap: colormap (default 'viridis').
    - scale: list [vmin, vmax] (default [0, 1]).
    - panel_labels: list of text labels (e.g. ['(a)', '(b)', ...]) (optional).
    - label_positions: tuple (x, y) in axes fraction coords for labels (default: (0.03, 0.9)).
    - fontsize: int for all text (default: 14).
    - figsize: tuple for fig size (only used if fig is created here).
    - nrows, ncols: layout for auto subplot creation (optional).
    - colorbar: bool, whether to add a shared colorbar (default False).
    - norm_to: "frame" (normalize each panel to its own max) or a
      numeric divisor to use instead (default "frame").
    - norm: bool, whether normalization is applied at all (default True).
    - subtract_neg, neg_delays: passed through to `get_momentum_map`.

    Returns:
    - fig, ax, im (image handle for colorbar)
    """
    E = np.atleast_1d(E)
    E = np.ravel(E)

    has_delay = "delay" in I.dims

    delays = np.atleast_1d(delays)
    
    if has_delay:
        delays = np.atleast_1d(delays)
        if len(delays) != len(E):
            # Match array lengths by cyclically resizing the shorter one
            if len(delays) < len(E):
                delays = np.resize(delays, len(E))
            elif len(delays) > len(E):
                E = np.resize(E, len(delays))
    else:  
        # Static data – ignore delays entirely
        delays = [None] * len(E)

    cmap = kwargs.get("cmap", cmap_LTL)
    scale = kwargs.get("scale", [0, 1])
    panel_labels = kwargs.get("panel_labels", False)
    label_positions = kwargs.get("label_positions", (0.0, 1.1))
    fontsize = kwargs.get("fontsize", 14)
    figsize = kwargs.get("figsize", (8, 5))
    nrows = kwargs.get("nrows", 1)
    ncols = kwargs.get("ncols", int(np.ceil(len(E) / nrows)))
    colorbar = kwargs.get("colorbar", False)
    norm_to = kwargs.get("norm_to", "frame")
    norm = kwargs.get("norm", True)
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    #d1, d2 = neg_delays[0], neg_delays[1]

    if ax is None or fig is None:
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        ax = np.ravel(ax)
    else:
        ax = np.ravel(ax)

    for i in range(len(E)):
        frame = get_momentum_map(I, E[i], E_int, delays[i], delay_int, **kwargs)
        
        if norm_to == "frame" and norm is True:
            frame = frame / frame.max()
        else:
            frame = frame / norm_to

        im = frame.plot.imshow(
            ax=ax[i],
            vmin=scale[0],
            vmax=scale[1],
            cmap=cmap,
            add_colorbar=False
        )

        # Consistent formatting for all axes
        ax[i].set_aspect(1)
        ax[i].set_xlim(-2, 2)
        ax[i].set_ylim(-2, 2)
        ax[i].set_xticks(np.arange(-2, 2.2, 1))
        for label in ax[i].xaxis.get_ticklabels()[1::2]:
            label.set_visible(False)

        ax[i].set_yticks(np.arange(-2, 2.1, 1))
        for label in ax[i].yaxis.get_ticklabels()[1::2]:
            label.set_visible(False)

        ax[i].set_xlabel(r'$k_x$, $\AA^{{-1}}$', fontsize=fontsize)
        ax[i].set_ylabel(r'$k_y$, $\AA^{{-1}}$', fontsize=fontsize)
        ax[i].set_title(fr"$E$ = {E[i]:.2f} eV", fontsize=fontsize)

        # Optional panel label
        if panel_labels is True:
            labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
            ax[i].text(
                label_positions[0], label_positions[1],
                labels[i],
                transform=ax[i].transAxes,
                fontsize=fontsize,
                fontweight='regular'
            )
    
    if colorbar == True:
        # Add a single shared colorbar for all panels (positioned in
        # figure-relative coordinates, not tied to any one axis)
        cbar_ax = fig.add_axes([1.02, 0.36, 0.025, 0.35])
        cbar = fig.colorbar(im, cax=cbar_ax, ticks=[0, 1])
        cbar.ax.set_yticklabels(['min', 'max'])

    fig.tight_layout()

    return fig, ax, im

def plot_kx_frame(I_res, ky, ky_int, delays = None, delay_int = None, fig=None, ax=None, **kwargs):
    """
    Plot one or more (E, kx) energy-momentum cuts (using `get_kx_E_frame`)
    at a fixed ky, one panel per delay value.

    Parameters:
    - I_res: xarray dataset (e.g. I_diff or I_res).
    - ky, ky_int: the specific ky value/window to plot.
    - delays: list of delay values.
    - delay_int: delay integration window (float).

    Optional kwargs:
    - fig, ax: matplotlib figure/axis (optional; created if not given).
    - cmap: colormap (default cmap_LTL).
    - scale: list [vmin, vmax] (default [0, 1]).
    - energy_limits: y-axis (energy) plot limits (default (1, 3)).
    - E_enhance: float, optional — draws a dashed horizontal reference
      line and rescales data above/below this energy independently.
    - subtract_neg, neg_delays: passed through to `get_kx_E_frame`.
    - norm_to: "frame" (normalize each panel to its own max) or a
      numeric divisor.
    - fontsize: int for all text (default: 14).
    - nrows, ncols: layout for auto subplot creation (optional).
    - figsize: figure size if creating new axes.

    Returns
    -------
    fig, ax, im
    """
    has_delay = "delay" in I_res.dims

    delays = np.atleast_1d(delays)
    
    if has_delay:
        delays = np.atleast_1d(delays)
    else:
        # Static data – ignore delays entirely
        delays = [None]

    nrows = kwargs.get("nrows", 1)
    ncols = kwargs.get("ncols", int(np.ceil(len(delays) / nrows)))
    figsize = kwargs.get("figsize", (8, 5))
    fontsize = kwargs.get("fontsize", 14)
    cmap = kwargs.get("cmap", cmap_LTL)
    scale = kwargs.get("scale", [0, 1])
    energy_limits=kwargs.get("energy_limits", (1,3))
    E_enhance = kwargs.get("E_enhance", None)
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    d1, d2 = neg_delays[0], neg_delays[1]
    norm_to = kwargs.get("norm_to", "frame")

    if ax is None or fig is None:
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        ax = np.ravel(ax)
    else:
        ax = np.ravel(ax)

    # Loop over the energy list to plot time traces at each energy
    for i, delay in enumerate(delays):
        # Get the frame for the given energy, kx, and delay
        kx_frame = get_kx_E_frame(I_res, ky, ky_int, delay, delay_int, subtract_neg=subtract_neg, neg_delays=neg_delays)
        
        if E_enhance is not None:    
            kx_frame = enhance_features(kx_frame, E_enhance, factor = 0, norm = True)
            ax[i].axhline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)

        if norm_to == "frame":
            kx_frame = kx_frame / kx_frame.max()
        else:
            kx_frame = kx_frame / norm_to

        im = kx_frame.T.plot.imshow(ax=ax[i], cmap=cmap, add_colorbar=False, vmin=scale[0], vmax=scale[1]) #kx, ky, t
        
        #ax[2].set_aspect(1)
        ax[i].set_xticks(np.arange(-2,2.2,1))
        for label in ax[i].xaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].set_yticks(np.arange(-7,4.1,.5))
        for label in ax[i].yaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax[i].set_xlabel(r'$k_x$, $\AA^{{-1}}$', fontsize = fontsize)
        ax[i].set_ylabel(r'$E - E_{{VBM}}, eV$', fontsize = fontsize)
        ax[i].set_title(fr'$k_y$ = {ky} $\pm$ {ky_int/2} $\AA^{{-1}}$', fontsize = fontsize)
        ax[i].tick_params(axis='both', labelsize=fontsize)
        ax[i].set_xlim(-2,2)
        ax[i].set_ylim(energy_limits[0], energy_limits[1])
        #if has_delay and delays[0] is not None:
        #    ax[i].text(-1.9, 2.7,  fr"$\Delta$t = {delay} $\pm$ {delay_int/2:.0f} fs", size=14)
    
    # Adjust layout
    fig.tight_layout()
    
    return fig, ax, im

def plot_ky_frame(I_res, kx, kx_int, delays=None, delay_int=None, fig=None, ax=None, **kwargs):
    """
    Plot one or more (E, ky) energy-momentum cuts (using `get_ky_E_frame`)
    at a fixed kx, one panel per delay value.

    Mirror counterpart of `plot_kx_frame` — see that function's
    docstring for the shared parameter/kwarg conventions (kx/kx_int
    here play the role that ky/ky_int played there).

    Returns
    -------
    fig, ax, im
    """

    has_delay = "delay" in I_res.dims
    
    if has_delay:
        delays = np.atleast_1d(delays)
    else:
        # Static data – ignore delays entirely
        delays = [None]

    nrows = kwargs.get("nrows", 1)
    ncols = kwargs.get("ncols", int(np.ceil(len(delays) / nrows)))
    figsize = kwargs.get("figsize", (8, 5))
    fontsize = kwargs.get("fontsize", 14)
    cmap = kwargs.get("cmap", "viridis")
    scale = kwargs.get("scale", [0, 1])
    energy_limits=kwargs.get("energy_limits", (1,3))
    E_enhance = kwargs.get("E_enhance", None)
    subtract_neg = kwargs.get("subtract_neg", False)
    neg_delays = kwargs.get("neg_delays", [-200, -100])
    d1, d2 = neg_delays[0], neg_delays[1]
    norm_to = kwargs.get("norm_to", "frame")

    if ax is None or fig is None:
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        ax = np.ravel(ax)
    else:
        ax = np.ravel(ax)
 
    # Loop over the energy list to plot time traces at each energy
    for i, delay in enumerate(delays):
        # Get the frame for the given energy, kx, and delay
        ky_frame = get_ky_E_frame(I_res, kx, kx_int, delay, delay_int, subtract_neg=subtract_neg, neg_delays=neg_delays)
        if E_enhance is not None:    
            ky_frame = enhance_features(ky_frame, E_enhance, factor = 0, norm = True)
            ax[i].axhline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)
                
        if norm_to == "frame":
            ky_frame = ky_frame / ky_frame.max()
        else:
            ky_frame = ky_frame / norm_to

        im = ky_frame.T.plot.imshow(ax=ax[i], cmap=cmap, add_colorbar=False, vmin=scale[0], vmax=scale[1]) #kx, ky, t
        
        #ax[2].set_aspect(1)
        ax[i].set_xticks(np.arange(-2,2.2,1))
        for label in ax[i].xaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].set_yticks(np.arange(-7,4.1,.5))
        for label in ax[i].yaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax[i].set_xlabel(r'$k_y$, $\AA^{-1}$', fontsize = fontsize)
        ax[i].set_ylabel(r'$E - E_{{VBM}}, eV$', fontsize = fontsize)
        ax[i].set_title(fr'$k_x$ = {kx} $\pm$ {kx_int/2} $\AA^{{-1}}$', fontsize = fontsize)
        ax[i].tick_params(axis='both', labelsize=fontsize)
        ax[i].set_xlim(-2,2)
        ax[i].set_ylim(energy_limits[0], energy_limits[1])
        #if has_delay and delays[0] is not None:
            #ax[i].text(-1.9, 2.7,  fr"$\Delta$t = {delay} $\pm$ {delay_int/2:.0f} fs", size=14)
    
    # Adjust layout
    fig.tight_layout()
    
    return fig, ax, im

def plot_k_cut(I_res, k_start, k_end, delays=None, delay_int=None, fig=None, ax=None, **kwargs):
    """
    Plot an arbitrary-direction E vs k-parallel cut (using `get_k_cut`),
    one panel per delay value, and optionally overlay the cut path on a
    separate momentum-map axis (`ax2`).

    Parameters
    ----------
    I_res : xr.DataArray
        Passed to `get_k_cut`.
    k_start, k_end : (float, float)
        Start/end (kx, ky) points defining the cut line.
    delays, delay_int : see `get_k_cut` / other plot_* functions.

    Keyword Args
    ------------
    n : int, default 200
        Number of points along the cut (passed to `get_k_cut`).
    w : float, default 0.2
        Perpendicular averaging width (passed to `get_k_cut`).
    ax2 : matplotlib.axes.Axes, optional
        If given, the cut's start/end points and the connecting dashed
        line are drawn on this axis (e.g. overlaid on a momentum map).
    cmap, scale, energy_limits, E_enhance, fontsize, figsize, nrows,
    ncols : cosmetic controls, same conventions as other plot_* funcs.

    Returns
    -------
    fig, ax, im
    """
        
    has_delay = "delay" in I_res.dims
    
    if has_delay:
        delays = np.atleast_1d(delays)
    else:
        # Static data – ignore delays entirely
        delays = [None]
    
    nrows = kwargs.get("nrows", 1)
    ncols = kwargs.get("ncols", int(np.ceil(len(delays) / nrows)))
    figsize = kwargs.get("figsize", (8, 5))
    fontsize = kwargs.get("fontsize", 14)
    cmap = kwargs.get("cmap", cmap_LTL)
    scale = kwargs.get("scale", [0, 1])
    energy_limits=kwargs.get("energy_limits", (-3,2.5))
    E_enhance = kwargs.get("E_enhance", None)
    ax2 = kwargs.get("ax2", None)
    n = kwargs.get("n", 200)
    w = kwargs.get("w", .2)

    if ax is None or fig is None:
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        ax = np.ravel(ax)
    else:
        ax = [ax]

    # Loop over the energy list to plot time traces at each energy
    for i, delay in enumerate(delays):
        # Get the frame for the given energy, kx, and delay
        k_frame = get_k_cut(I_res, k_start, k_end, delay = delay, delay_int = delay_int, n = n, w = w)
        k_frame = k_frame/np.max(k_frame)

        if E_enhance is not None:    
            k_frame = enhance_features(k_frame, E_enhance, factor = 0, norm = True)
            ax[i].axhline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)

        #im = ax[i].pcolormesh(k_vals, E_vals, k_cut, shading='auto', cmap=cmap_LTL)
        im = k_frame.plot.imshow(ax=ax[i], cmap=cmap, add_colorbar=False, vmin=scale[0], vmax=scale[1]) #kx, ky, t
        
        #ax[2].set_aspect(1)
        ax[i].set_xticks(np.arange(-2,3.5,.5))
        for label in ax[i].xaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].set_yticks(np.arange(-4,4.1,0.5))
        for label in ax[i].yaxis.get_ticklabels()[1::2]:
            label.set_visible(False)
        ax[i].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax[i].set_xlabel(r'$k_{//}$, $\AA^{{-1}}$', fontsize = 18)
        ax[i].set_ylabel(r'$E - E_{{VBM}}, eV$', fontsize = 18)
        ax[i].set_title("E vs k slice", color = 'black', fontsize = 18)
        ax[i].tick_params(axis='both', labelsize=16)
        ax[i].set_xlim(0,k_frame.k.values.max())
        ax[i].set_ylim(energy_limits[0], energy_limits[1])
        
        if ax2 is not None:
            # Overlay start/end points and connecting line of the cut on
            # a separate (e.g. momentum-map) axis for visual reference
            ax2.plot(k_start[0], k_start[1], color = 'purple', marker = 'o')
            ax2.plot(k_end[0], k_end[1], color = 'purple', marker = 'o')
            ax2.plot([k_start[0], k_end[0]], [k_start[1], k_end[1]], color = 'purple', linestyle = 'dashed')

        if has_delay and delays[0] is not None:
            ax[i].text(-1.9, 2.7,  fr"$\Delta$t = {delay} $\pm$ {delay_int/2:.0f} fs", size=14)
        #ax[i].set_aspect(1)

    # Adjust layout
    fig.tight_layout()
    
    return fig, ax, im

def plot_time_traces(I_res, E, E_int, k, k_int, norm_trace=True, subtract_neg=True, neg_delays=(-500, -150), fig=None, ax=None, **kwargs):
    """
    Plot multiple pump-probe time traces (one per energy in `E`, all at
    the same momentum/angle window `k`/`k_int`) overlaid on one axis,
    using `get_time_trace`.

    Parameters:
    - I_res: xarray dataset (e.g. I_diff or I_res). Must contain "delay".
    - E: list of energies for the time trace plot.
    - E_int: energy integration window width.
    - k, k_int: momentum/angle coordinates (and widths) at which to
      extract each time trace — same value used for every energy in `E`.
    - norm_trace: whether to normalize each trace (default: True).
    - subtract_neg: whether to subtract the mean of the negative delays (default: True).
    - neg_delays: range for background subtraction (default: (-500, -150)).
    - fig: matplotlib figure object (optional).
    - ax: axes object (optional).

    Optional kwargs:
    - colors: list of colors cycled through per energy
      (default ['Black', 'Maroon', 'Blue', 'Purple', 'Green', 'Grey']).
    - legend: bool, whether to draw a legend (default True).
    - fontsize: font size for all text (default: 14).
    
    Returns:
    - fig, ax, tr (figure, axis, and last line handle plotted).

    Notes
    -----
    If `I_res` has no "delay" dimension, prints a warning and returns
    `None` (no time trace to plot).
    """
    fontsize = kwargs.get("fontsize", 14)
    colors = kwargs.get("colors", ['Black', 'Maroon', 'Blue', 'Purple', 'Green', 'Grey'])
    legend = kwargs.get("legend", True)
    label = kwargs.get("label", None)

    #(kx, ky), (kx_int, ky_int) = k, k_int
    E = np.atleast_1d(E)
    #k = np.atleast_1d(k)
    #if len(E) > len(k):
     #   k = np.resize(k, len(E))
    #if len(E) < len(k):
        #E = np.resize(E, len(k))        
    
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    has_delay = "delay" in I_res.dims

    if has_delay is False:
        print('No Delay axis! Cannot plot time trace.')
        
        return

    #for i, (E, k) in enumerate(zip(E, k)):
    for E, colors_i in zip(E, colors):
        #if label is None:
        label = f'E = {E:.2f} eV'

        trace = get_time_trace(I_res, E, E_int, k, k_int, norm_trace=norm_trace, subtract_neg=subtract_neg, neg_delays=neg_delays)
        
        #tr = ax.plot(trace.coords['delay'].values, trace.values, label=label, color = colors_i, linewidth=2)
        tr, = trace.plot(ax = ax, label=label, color = colors_i, linewidth=2)

    # Formatting
    ax.set_xlabel('Delay, fs', fontsize=fontsize)
    ax.set_ylabel('Intensity' , fontsize=fontsize)
    
    ax.xaxis.reset_ticks()
    ax.yaxis.reset_ticks()

    # Choose tick spacing depending on whether the delay axis is fs- or
    # ps-scale (i.e. whether it spans less than 1500 in its own units)
    if trace.delay.values.max() < 1500:
        ax.set_xticks(np.arange(-1200, 1600, 100))
    else:
        ax.set_xticks(np.arange(-2000, 5000, 500))
    
    for label in ax.xaxis.get_ticklabels():
        label.set_visible(True)

    for label in ax.xaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    
    ax.set_yticks(np.arange(-0.5,1.25,0.25))
    for label in ax.yaxis.get_ticklabels()[1::2]:
        label.set_visible(False)

    if subtract_neg is True:
        ax.set_ylim(-0.1, 1.1)
    else:
        ax.set_ylim(0, 1.1)

    ax.tick_params(axis='both', labelsize=fontsize-1)    
    ax.set_xlim(I_res.delay[1], I_res.delay[-1])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    if legend is True:
        ax.legend(fontsize=fontsize-2, frameon=False)
    
    fig.tight_layout()

    return fig, ax, tr

def plot_phoibos_frame(I_res, delay=None, delay_int=None, fig=None, ax=None, **kwargs):
    """
    Plot a raw hemispherical-analyzer-style (E, angle) frame ("Phoibos"
    is a common commercial hemispherical electron analyzer), optionally
    delay-selected and/or pump-induced-change (subtract_neg) processed,
    and optionally further sliced along a second angular dimension
    ("angle" or "tilt").

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain "E" and "angle" (optionally "tilt", "delay").
    delay, delay_int : float, optional
        Delay window to select; if `delay` is None, averages over all
        delays (within the subtract_neg-processed or raw data,
        depending on `subtract_neg`).

    Keyword Args
    ------------
    subtract_neg : bool, default False
        If True, computes I_diff = I_res - <I_res>(neg_delays) first,
        and all delay-selection/averaging happens on I_diff.
    neg_delays : (float, float), default [-500, -100]
    angle, angle_int : float, optional
        If both given, integrates over this angle window.
    tilt, tilt_int : float, optional
        Used only if `angle`/`angle_int` are not both given; integrates
        over this tilt window instead.
    angle_limits : (float, float), optional
        If given, sets the x-axis (angle) plot limits.
    energy_limits : (float, float), default (I_res.E min, I_res.E max)
        y-axis (energy) plot limits; also used to draw a dashed
        reference line at the lower bound.
    E_enhance : float, optional
        If given (and less than the max energy present), contrast the
        data above/below this energy independently via
        `enhance_features`, and draw a dashed reference line there
        instead of at `energy_limits[0]`. Otherwise the frame is simply
        normalized by its own max.
    cmap, scale, fontsize, figsize : cosmetic controls; `scale` defaults
        to [-1, 1] with diverging colormap `cmap_LTL2` when
        `subtract_neg` is True, else [0, 1] with `cmap_LTL`.

    Side Effects
    ------------
    Formats and populates `ax` with the resulting image (no return of
    the frame; the function does not explicitly `return` a value).
    """
    subtract_neg = kwargs.get("subtract_neg", False)
    #xlabel = kwargs.get("xlabel", 'Delay, ps')
    #ylabel = kwargs.get("ylabel", 'Intensity')
    fontsize = kwargs.get("fontsize", 14)
    figsize = kwargs.get("figsize", (8, 6))
    neg_delays = kwargs.get("neg_delays", [-500, -100])
    E_enhance = kwargs.get("E_enhance", None)
    angle, angle_int = kwargs.get("angle", None), kwargs.get("angle_int", None)
    tilt, tilt_int = kwargs.get("tilt", None), kwargs.get("tilt_int", None)
    angle_limits =  kwargs.get("angle_limits", None)
    energy_limits  =kwargs.get("energy_limits", (I_res.E.values[0],I_res.E.values[-1]))

    if subtract_neg is True : 
        cmap = kwargs.get("cmap", cmap_LTL2)
        scale = kwargs.get("scale", [-1, 1])
    else:
        cmap = kwargs.get("cmap", cmap_LTL)
        scale = kwargs.get("scale", [0, 1])

    d1, d2 = neg_delays[0], neg_delays[1]
    
    if ax is None or fig is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    if "delay" in I_res.dims:
        I_diff = I_res - I_res.loc[{"delay":slice(d1,d2)}].mean(dim='delay')

        if delay is not None:
            if subtract_neg is True: 
                frame = I_diff.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim='delay')

            else:
                frame = I_res.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim='delay')

        if delay is None:
            if subtract_neg is True: 
                frame = I_diff.mean(dim='delay')

            else:
                frame = I_res.mean(dim='delay')
    else:
        frame = I_res

    if angle is not None and angle_int is not None:
        frame = I_res.loc[{"angle":slice(angle - angle_int/2, angle + angle_int/2)}].mean(dim="angle")
    elif tilt is not None and tilt_int is not None:
        frame = I_res.loc[{"tilt":slice(tilt - tilt_int/2, tilt + tilt_int/2)}].mean(dim="tilt")

    if E_enhance is not None and E_enhance < frame.E.values.max():
        frame = enhance_features(frame, E_enhance, factor = 0, norm = True)
        ax.axhline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)
    else:
        #frame = enhance_features(frame, energy_limits[0], factor = 0, norm = True)
        frame = frame/np.max(frame)

    ph = frame.T.plot.imshow(ax = ax, vmin = scale[0], vmax = scale[1], cmap = cmap, add_colorbar=False)
   
    ax.set_xlabel('Angle, deg', fontsize = fontsize)
    ax.set_ylabel(r'E - E$_{VBM}$, eV', fontsize = fontsize)
    ax.set_yticks(np.arange(-5,3.5,0.5))
    if angle_limits is not None:
        ax.set_xlim(angle_limits[0], angle_limits[-1])
    ax.set_ylim(energy_limits[0], energy_limits[1])
    ax.set_title('Frame')
    ax.axhline(energy_limits[0], linestyle = 'dashed', color = 'black', linewidth = 1)
    ax.tick_params(axis='both', labelsize=fontsize-1)    

    for label in ax.yaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    #hor = I_res.delay[-1] - I_res.delay[1]
    #ver =  energy_limits[1] - energy_limits[0]
    #aspra = hor/ver 
    #ax[1].set_aspect(aspra)
    ax.set_aspect("auto")

    # Adjust layout to avoid overlap
    fig.tight_layout()   

def plot_tilt_map(I_res, delay=None, delay_int=None, fig=None, ax=None, **kwargs):
    """
    Plot a constant-energy (angle, tilt) map — the two-angle analogue of
    `plot_momentum_maps`, useful before/instead of converting raw
    analyzer angles into (kx, ky) momentum space.

    Parameters
    ----------
    I_res : xr.DataArray
        Must contain "E", "angle", "tilt" (optionally "delay").
    delay, delay_int : float, optional
        Delay window to select; see `plot_phoibos_frame` for the same
        delay-handling / subtract_neg pattern.

    Keyword Args
    ------------
    E, E_int : float, default 0, 0.2
        Center energy and integration width for the constant-energy
        slice.
    subtract_neg, neg_delays : see `plot_phoibos_frame`.
    angle, angle_int, tilt, tilt_int : float, optional
        Optional additional 1D slicing before taking the energy slice
        (uncommon — normally the whole angle/tilt range is kept).
    cmap, scale, fontsize, figsize : cosmetic controls; same
        `subtract_neg`-dependent defaults as `plot_phoibos_frame`.

    Side Effects
    ------------
    Formats and populates `ax` with the resulting image (no explicit
    return value).
    """
    subtract_neg = kwargs.get("subtract_neg", False)
    #xlabel = kwargs.get("xlabel", 'Delay, ps')
    #ylabel = kwargs.get("ylabel", 'Intensity')
    fontsize = kwargs.get("fontsize", 14)
    figsize = kwargs.get("figsize", (8, 6))
    energy_limits  =kwargs.get("energy_limits", (I_res.E.values[0],I_res.E.values[-1]))
    neg_delays = kwargs.get("neg_delays", [-500, -100])
    E_enhance = kwargs.get("E_enhance", None)
    angle, angle_int = kwargs.get("angle", None), kwargs.get("angle_int", None)
    tilt, tilt_int = kwargs.get("tilt", None), kwargs.get("tilt_int", None)
    E = kwargs.get("E", 0)
    E_int = kwargs.get("E_int", 0.2)

    if subtract_neg is True : 
        cmap = kwargs.get("cmap", cmap_LTL2)
        scale = kwargs.get("scale", [-1, 1])
    else:
        cmap = kwargs.get("cmap", cmap_LTL)
        scale = kwargs.get("scale", [0, 1])

    d1, d2 = neg_delays[0], neg_delays[1]
    
    if ax is None or fig is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    if "delay" in I_res.dims:
        I_diff = I_res - I_res.loc[{"delay":slice(d1,d2)}].mean(dim='delay')

        if delay is not None:
            if subtract_neg is True: 
                frame = I_diff.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim='delay')

            else:
                frame = I_res.loc[{"delay":slice(delay-delay_int/2,delay+delay_int/2)}].mean(dim='delay')

        if delay is None:
            if subtract_neg is True: 
                frame = I_diff.mean(dim='delay')

            else:
                frame = I_res.mean(dim='delay')
    else:
        frame = I_res

    if angle is not None and angle_int is not None:
        frame = frame.loc[{"angle":slice(angle - angle_int/2, angle + angle_int/2)}].mean(dim="angle")
    elif tilt is not None and tilt_int is not None:
        frame = frame.loc[{"tilt":slice(tilt - tilt_int/2, tilt + tilt_int/2)}].mean(dim="tilt")

    frame = frame.loc[{"E":slice(E-E_int/2, E+E_int/2)}].mean(dim="E")
    frame = frame/np.max(frame)

    ph = frame.T.plot.imshow(ax = ax, vmin = scale[0], vmax = scale[1], cmap = cmap, add_colorbar=False)
   
    ax.set_xlabel('Angle, deg', fontsize = fontsize)
    ax.set_ylabel('Angle, deg', fontsize = fontsize)
    ax.set_yticks(np.arange(-30, 35, 5))
    ax.set_xlim(I_res.angle[1], I_res.angle[-1])
    ax.set_ylim(I_res.tilt[1], I_res.tilt[-1])
    ax.set_title('Tilt Map')
    #ax.axhline(energy_limits[0], linestyle = 'dashed', color = 'black', linewidth = 1)
    ax.tick_params(axis='both', labelsize=fontsize-1)    

    for label in ax.yaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    #hor = I_res.delay[-1] - I_res.delay[1]
    #ver =  energy_limits[1] - energy_limits[0]
    #aspra = hor/ver 
    #ax[1].set_aspect(aspra)
    ax.set_aspect("auto")

    # Adjust layout to avoid overlap
    fig.tight_layout()   

def plot_waterfall(I_res, kx, kx_int, ky=None, ky_int=None, fig=None, ax=None, **kwargs):
    """
    Plot the "waterfall" of intensity vs (E, delay), momentum-integrated
    over a (kx, ky) box (or angle window), using `get_waterfall`.

    Parameters:
    - I_res: xarray dataset with intensity data. Must contain "delay".
    - kx: kx value around which to extract the data (in 1/Å) — or, for
      "angle"-only data, the angle value.
    - kx_int: integration window for kx (in 1/Å) — or angle window.
    - ky: ky value around which to extract the data (in 1/Å). Ignored
      for "angle"-only data.
    - ky_int: integration window for ky (in 1/Å). Ignored for
      "angle"-only data.

    Optional kwargs:
    - cmap: colormap for the waterfall plot (default cmap_LTL, or
      cmap_LTL2 if subtract_neg is True).
    - scale: [vmin, vmax] for normalization (default [0, 1], or
      [-1, 1] if subtract_neg is True).
    - xlabel: label for the x-axis (default 'Delay, ps') — NOTE: not
      actually applied to the axis; the axis label is hard-coded to
      'Delay, fs' below.
    - ylabel: label for the y-axis (default 'Intensity') — also not
      actually applied; hard-coded to 'E - E_VBM, eV' below.
    - fontsize: font size for the labels (default: 14).
    - figsize: figure size (default (10, 6)).
    - subtract_neg, neg_delays: passed through to `get_waterfall`.
    - E_enhance: draws a dashed horizontal reference line at this
      energy.
    - energy_limits: y-axis (energy) plot limits.

    Returns:
    - fig, ax, wf: figure, axis, and image handle for the plot.

    Notes
    -----
    If `I_res` has no "delay" dimension, prints a warning and returns
    `None` (no waterfall to plot).
    """

    has_delay = "delay" in I_res.dims
    subtract_neg = kwargs.get("subtract_neg", False)

    if subtract_neg is True : 
    
        cmap = kwargs.get("cmap", cmap_LTL2)
        scale = kwargs.get("scale", [-1, 1])
    else:
        cmap = kwargs.get("cmap", cmap_LTL)
        scale = kwargs.get("scale", [0, 1])

    xlabel = kwargs.get("xlabel", 'Delay, ps')
    ylabel = kwargs.get("ylabel", 'Intensity')
    fontsize = kwargs.get("fontsize", 14)
    figsize = kwargs.get("figsize", (10, 6))
    energy_limits=kwargs.get("energy_limits", (-1,I_res.E.values.max()))
    neg_delays = kwargs.get("neg_delays", [-250, -120])
    E_enhance = kwargs.get("E_enhance", None)

    d1, d2 = neg_delays[0], neg_delays[1]
    
    if ax is None or fig is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    if has_delay is False:
        print('No Delay axis! Cannot plot Waterfall.')
        
        return

    waterfall = get_waterfall(I_res, kx, kx_int, ky, ky_int, **kwargs)

    wf = waterfall.plot.imshow(ax = ax, vmin = scale[0], vmax = scale[1], cmap = cmap, add_colorbar=False)
    #waterfall.plot.imshow(ax = ax, cmap = cmap, add_colorbar=False)
    
    if E_enhance is not None:
        ax.axhline(E_enhance, linestyle = 'dashed', color = 'black', linewidth = 1)

    # ax[i].set_xticks(np.arange(-4, 4, 1))
    # for label in ax[i].xaxis.get_ticklabels()[1::2]:
    #     label.set_visible(False)

    # ax[i].set_yticks(np.arange(-2, 2.1, 1))
    # for label in ax[i].yaxis.get_ticklabels()[1::2]:
    #     label.set_visible(False)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    ax.set_xlabel('Delay, fs', fontsize = fontsize)
    ax.set_ylabel(r'E - E$_{VBM}$, eV', fontsize = fontsize)
    ax.set_yticks(np.arange(-1,4.5,0.5))
    ax.tick_params(axis='both', labelsize=fontsize-1)    
    ax.set_xlim(I_res.delay[1], I_res.delay[-1])
    ax.set_ylim(energy_limits[0], energy_limits[1])
    ax.set_title('$k$-Integrated')
    ax.axhline(energy_limits[0], linestyle = 'dashed', color = 'black', linewidth = 1)
    
    for label in ax.yaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    hor = I_res.delay[-1] - I_res.delay[1]
    ver =  energy_limits[1] - energy_limits[0]
    aspra = hor/ver 
    #ax[1].set_aspect(aspra)
    ax.set_aspect("auto")

    # Adjust layout to avoid overlap
    fig.tight_layout()

    return fig, ax, wf

def add_rect(dim1, dim1_int, dim2, dim2_int, ax, **kwargs):
        """
        Draw a shaded rectangle on `ax` to visually indicate an
        integration region (e.g. the (kx,ky) or (E,k) box used to
        extract a trace/EDC elsewhere), centered at (dim1, dim2) with
        full widths (dim1_int, dim2_int).

        Parameters
        ----------
        dim1, dim1_int : float
            Center and full width along the horizontal (x) axis.
        dim2, dim2_int : float
            Center and full width along the vertical (y) axis.
        ax : matplotlib.axes.Axes

        Keyword Args
        ------------
        edgecolor : default None
        facecolor : default 'grey'
        alpha : default 0.5

        Returns
        -------
        matplotlib.patches.Rectangle
            The rectangle patch that was added to `ax`.
        """
        edgecolor = kwargs.get("edgecolor", None)
        facecolor = kwargs.get("facecolor", 'grey')
        alpha = kwargs.get("alpha", 0.5)

        rect = (Rectangle((dim1-dim1_int/2, dim2-dim2_int/2), dim1_int, dim2_int , linewidth=.5,\
                             edgecolor=edgecolor, facecolor=facecolor, alpha = alpha))
        ax.add_patch(rect) #Add rectangle to plot
        
        return rect

def overlay_bz(shape_type, a, b, ax, color, **kwargs):

    """
    Overlays a (repeated) Brillouin zone (BZ) polygon on a momentum-space
    imshow plot, for either a rectangular or hexagonal lattice.

    Parameters:
    - shape_type: 'rectangular' or 'hexagonal'.
    - a, b: lattice constants in x and y direction (used to scale the BZ
      polygon size; `b` is unused for the hexagonal case).
    - ax: matplotlib axes object to draw on.
    - color: color for the polygon edge.

    Keyword Args
    ------------
    repeat : int, default 0
        Number of BZ repeats to draw in each direction beyond the
        central one (i.e. draws a (2*repeat+1) x (2*repeat+1) tiling).
    rotation_deg : float, default 0
        Rotation applied to the base BZ shape before tiling.

    Side Effects
    ------------
    Adds one `Polygon` patch per repeated BZ to `ax`, plus a marker and
    a "$\\Gamma$" label at the (0,0)-centered BZ.

    Raises
    ------
    ValueError
        If `shape_type` is not 'rectangular' or 'hexagonal'.
    """

    repeat=kwargs.get("repeat", 0)
    rotation_deg=kwargs.get("rotation_deg", 0)

    def make_rect_bz(a, b):
        # Rectangular BZ corners at (+-pi/a, +-pi/b)
        X = np.pi / a
        Y = np.pi / b
        return [(-X, -Y), (X, -Y), (X, Y), (-X, Y)]

    def make_hex_bz(a):
        # Regular hexagon BZ vertices for a hexagonal lattice constant a
        radius = 4 * np.pi / (3 * a)
        angles = np.linspace(0, 2*np.pi, 7)[:-1] + np.pi/6
        return [(radius * np.cos(a), radius * np.sin(a)) for a in angles]

    def rotate_shape(coords, angle_deg):
        angle_rad = np.deg2rad(angle_deg)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        return [(x*cos_a - y*sin_a, x*sin_a + y*cos_a) for x, y in coords]
        
    # Choose the shape
    if shape_type == 'rectangular':
        base_shape = make_rect_bz(a, b)
        dx, dy = 2 * np.pi / a, 2 * np.pi / b
    elif shape_type == 'hexagonal':
        base_shape = make_hex_bz(a)
        # approximate hexagon repetition spacing
        dx, dy = 4 * np.pi / (3 * a), 4 * np.pi / (3 * a)
    else:
        raise ValueError(f"Unsupported shape type: {shape_type}")
    
    # Rotate shape
    shape = rotate_shape(base_shape, rotation_deg)

    # Translate shape to center
    center = (0,0)
    cx, cy = center

    if shape_type == 'hexagonal':
        # Use reciprocal lattice vectors for proper hex tiling
        #b1 = np.array([4 * np.pi / (3 * a), 0])
        #b2 = np.array([-2 * np.pi / (3 * a), 2 * np.pi / (np.sqrt(3) * a)])
        b1 = (2 * np.pi / a) * np.array([1, -1 / np.sqrt(3)])
        b2 = (2 * np.pi / a) * np.array([0, 2 / np.sqrt(3)])
        for i in range(-repeat, repeat + 1):
            for j in range(-repeat, repeat + 1):
                offset = cx + i * b1[0] + j * b2[0], cy + i * b1[1] + j * b2[1]
                translated_shape = [(x + offset[0], y + offset[1]) for x, y in shape]
                patch = Polygon(translated_shape, closed=True, edgecolor=color,
                                facecolor='none', linewidth=2, alpha=0.75)
                ax.add_patch(patch)
                if i == 0 and j == 0 and np.allclose(center, (0, 0)):
                    ax.plot(0, 0, 'ko', markersize=4, alpha=0.75)
                    ax.text(0.1, 0.1, fr'$\Gamma$', size=12)

    else:
        # Rectangular grid tiling
        for i in range(-repeat, repeat + 1):
            for j in range(-repeat, repeat + 1):
                offset_x = cx + i * dx
                offset_y = cy + j * dy
                translated_shape = [(x + offset_x, y + offset_y) for x, y in shape]
                patch = Polygon(translated_shape, closed=True, edgecolor=color,
                                facecolor='none', linewidth=2, alpha=0.75)
                ax.add_patch(patch)
                if i == 0 and j == 0 and np.allclose(center, (0, 0)):
                    ax.plot(0, 0, 'ko', markersize=4, alpha=0.75)
                    ax.text(0.1, 0.1, fr'$\Gamma$', size=12)

    #bz = Rectangle((0-X, 0-Y), 2*X, 2*Y , linewidth=2, edgecolor=color, facecolor='none', alpha = 0.75)

    #ax.add_patch(bz) #Add bz to plot
    #ax.plot(0,0, 'ko', markersize = 4, alpha = 0.75)
    #ax.plot([0, 0], [Y-0.1, Y+0.1], color = 'black', alpha = 0.75)
    #ax.plot([-X-0.1, -X+0.1], [0, 0], color = 'black', alpha = 0.75)
    #ax.text(-X-0.45, 0, 'X', size=12)
    #ax.text(0, Y+0.15, 'Y', size=12)
    #ax.text(0.1, 0.1, fr'$\Gamma$', size=12)

#I_sum, I_pos, I_pos_sum, I_neg, I_neg_sum = get_data_chunks([-180,-100], t0, ax_delay_offset) #Get the Neg and Pos delay time arrays

#%% ==========================================================================
# SECTION 2b: CUSTOM COLORMAPS
# Colormaps used as the plotting defaults above (cmap_LTL / cmap_LTL2,
# instantiated at the bottom of this file).
# =============================================================================

def custom_colormap(CMAP, lower_portion_percentage):
    """
    Build a "white-to-colormap" sequential colormap: the bottom
    `lower_portion_percentage` fraction of the new colormap linearly
    fades from white to the first color of `CMAP` (after trimming its
    darkest ~22% / 56-of-256 entries), and the remaining fraction is the
    (trimmed) original colormap `CMAP`.

    Useful for ARPES-style intensity plots where the true zero-intensity
    background should render as white rather than the colormap's own
    (often dark/non-white) minimum color.

    Parameters
    ----------
    CMAP : str
        Name of a registered matplotlib colormap (e.g. 'viridis').
    lower_portion_percentage : float
        Fraction (0 < x <= 1) of the resulting colormap devoted to the
        white -> first-color fade region. Implemented as
        `lower_portion = int(1/lower_portion_percentage) - 1`, i.e. the
        white-fade section has `200/lower_portion` entries.

    Returns
    -------
    matplotlib.colors.ListedColormap
        Named 'custom'.
    """
    # create a colormap that consists of
    # - 1/5 : custom colormap, ranging from white to the first color of the colormap
    # - 4/5 : existing colormap
    
    # set upper part: 4 * 256/4 entries
    CMAP = plt.get_cmap(CMAP)
    upper =  CMAP(np.arange(256))
    upper = upper[56:,:]
    #upper = upper[0:,:]

    # - initialize all entries to 1 to make sure that the alpha channel (4th column) is 1
    lower_portion = int(1/lower_portion_percentage) - 1
    
    lower = np.ones((int(200/lower_portion),4))
    # - modify the first three columns (RGB):
    #   range linearly between white (1,1,1) and the first color of the upper colormap
    for i in range(3):
      lower[:,i] = np.linspace(1, upper[0,i], lower.shape[0])
    
    # combine parts of colormap
    cmap = np.vstack(( lower, upper ))
    
    # convert to matplotlib colormap
    custom_cmap = mpl.colors.ListedColormap(cmap, name='custom', N=cmap.shape[0])
    
    return custom_cmap

def create_custom_diverging_colormap(map1, map2):
    """
    Build a diverging colormap for pump-induced-change ("difference")
    plots: negative values use the reversed `map1` colormap (e.g.
    'Blues'), positive values use `cmap_LTL` (the custom colormap
    defined via `custom_colormap`, built from 'viridis' regardless of
    the `map2` argument — see Notes).

    Parameters
    ----------
    map1 : str
        Name of the matplotlib colormap used for the negative
        (below-zero) half.
    map2 : str
        Unused — kept for API compatibility. The positive half is always
        set to the module-level `cmap_LTL` colormap.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Named 'seismic_viridis'.

    Notes
    -----
    `map2` is read via `plt.get_cmap(map1)` and then immediately
    overwritten with `cmap_LTL` — this appears to be leftover/dead code
    from an earlier version, preserved here as-is.
    """
    # Create the negative part from seismic (from 0.5 to 1 -> blue to white)
    seismic = plt.get_cmap(map1)
    seismic_colors = seismic(np.linspace(0, 1, 128))  # -1 to 0

    # Create the positive part from viridis (from 0 to 1)
    viridis = plt.get_cmap(map1)
    viridis = cmap_LTL
    viridis_colors = viridis(np.linspace(0, 1, 128))  # 0 to 1

    # Combine both
    combined_colors = np.vstack((seismic_colors[::-1], viridis_colors))

    # Create a new colormap
    custom_colormap = LinearSegmentedColormap.from_list('seismic_viridis', combined_colors)

    return custom_colormap

#%% ==========================================================================
# SECTION 3: FITTING
# Physics-motivated model functions for time traces (mono-/bi-
# exponential rise/decay), instrument-response-function (IRF)
# convolution helpers, and wrappers around scipy.optimize.curve_fit.
# =============================================================================

def monoexp(t, A, tau):
    """Single exponential decay starting at t=0: A*exp(-t/tau) for t>=0, else 0."""
    return A * np.exp(-t / tau) * (t >= 0)  # Ensure decay starts at t=0

# Define the biexponnential decay function (Exciton)    
def biexp(t, A, tau1, B, tau2):
    """Sum of two exponential decays starting at t=0: A*exp(-t/tau1) + B*exp(-t/tau2), for t>=0."""
    return ( A * np.exp(-t / tau1) + B * np.exp(-t / tau2))  * (t >= 0)  # Ensure decay starts at t=0

# Define the conduction band model: exponential rise + decay
def exp_rise_monoexp_decay(t, A, tau_rise, tau_decay1):
    """Exponential rise (time constant tau_rise) multiplied by a single
    exponential decay (time constant tau_decay1), for t>=0."""
    return A * (1 - np.exp(-t / tau_rise)) * (np.exp(-t / tau_decay1)) * (t >= 0)

def exp_rise_biexp_decay(t, A, tau_rise, D, tau_decay1, tau_decay2):
    """Exponential rise (tau_rise) multiplied by a weighted sum of two
    decay components (fractions D and 1-D, time constants tau_decay1
    and tau_decay2), for t>=0."""
    return A * (1 - np.exp(-t / tau_rise)) * (D * np.exp(-t / tau_decay1) + (1-D) * np.exp(-t / tau_decay2)) * (t >= 0)

# Define the Instrumental Response Function (IRF) as a Gaussian
def IRF(t, sigma_IRF):
    """Normalized Gaussian instrument response function with std. dev. sigma_IRF, centered at t=0."""
    return np.exp(-t**2 / (2 * sigma_IRF**2)) / (sigma_IRF * np.sqrt(2 * np.pi))

# Convolution of the signal with the IRF
def convolved_signal_1(t, signal_function, sigma_IRF, *params):
    """
    Convolve `signal_function(t, *params)` with a centered Gaussian IRF
    of width `sigma_IRF`, using FFT-based convolution (`mode='same'`).

    NOTE: superseded by `convolved_signal` below, which pads the time
    axis to avoid edge artifacts; kept here (unused elsewhere in this
    module) for reference / backwards compatibility.
    """
    dt = np.mean(np.diff(t))  # Time step
    signal = signal_function(t, *params)  # Compute signal
    irf = IRF(t - t[len(t)//2], sigma_IRF)  # Shift IRF to center
    irf /= np.sum(irf) * dt  # Normalize IRF
    convolved = fftconvolve(signal, irf, mode='same') * dt  # Convolve with IRF
    return convolved

def convolved_signal(t, signal_function, sigma_IRF, *params):
    """
    Convolve `signal_function(t, *params)` with a centered Gaussian IRF
    of width `sigma_IRF`, evaluated on a zero-padded extension of `t`
    (padding = 5*sigma_IRF worth of samples on each side) to suppress
    edge/wrap-around artifacts from the FFT convolution, then trims back
    to the original `t` range.

    Parameters
    ----------
    t : array
        Time axis (assumed uniformly spaced) on which to evaluate the
        convolved signal.
    signal_function : callable
        `signal_function(t, *params)` — one of `monoexp`, `biexp`,
        `exp_rise_monoexp_decay`, `exp_rise_biexp_decay`, etc.
    sigma_IRF : float
        Standard deviation of the Gaussian IRF.
    *params
        Additional positional parameters passed to `signal_function`.

    Returns
    -------
    ndarray
        The IRF-convolved signal, same shape as `t`.
    """
    dt = np.mean(np.diff(t))

    # Extend the time axis on both sides to avoid edge effects
    pad_width = int(5 * sigma_IRF / dt)  # enough padding for Gaussian tail
    t_pad = np.linspace(t[0] - pad_width * dt, t[-1] + pad_width * dt, len(t) + 2 * pad_width)

    # Evaluate signal on the extended time axis
    signal_ext = signal_function(t_pad, *params)

    # Create centered Gaussian IRF
    irf = np.exp(-((t_pad - np.median(t_pad)) ** 2) / (2 * sigma_IRF ** 2))
    irf /= np.sum(irf) * dt  # Normalize area under the IRF to 1

    # Convolve using FFT
    conv_ext = fftconvolve(signal_ext, irf, mode='same') * dt

    # Trim back to original t range
    convolved = conv_ext[pad_width : -pad_width]
    
    return convolved

def make_convolved_model(base_model, t, sigma_IRF):
    """
    Factory that returns a `curve_fit`-compatible callable
    `model(t_fit, *params)` implementing `base_model` convolved with a
    fixed-width Gaussian IRF, using the same zero-padding strategy as
    `convolved_signal` (precomputed once here for efficiency, since
    `sigma_IRF` and the padded time axis don't change between fit
    evaluations).

    Parameters
    ----------
    base_model : callable
        Unconvolved model function, e.g. `monoexp`.
    t : array
        Time axis (assumed uniformly spaced) the model will be fit on.
    sigma_IRF : float
        Fixed Gaussian IRF width used for every evaluation of the
        returned model.

    Returns
    -------
    callable
        `model(t_fit, *params)` suitable for passing to
        `scipy.optimize.curve_fit`.
    """
    dt = np.mean(np.diff(t))
    pad_width = int(5 * sigma_IRF / dt)
    t_pad = np.linspace(t[0] - pad_width * dt, t[-1] + pad_width * dt, len(t) + 2 * pad_width)

    # Centered Gaussian IRF
    irf = np.exp(-((t_pad - np.median(t_pad)) ** 2) / (2 * sigma_IRF ** 2))
    irf /= np.sum(irf) * dt

    def model(t_fit, *params):
        signal_ext = base_model(t_pad, *params)
        conv_ext = fftconvolve(signal_ext, irf, mode='same') * dt
        return conv_ext[pad_width : -pad_width]

    return model

# Registry mapping model name -> unconvolved model function, used by
# `fit_time_trace` and `print_fit_results` to look up functions/params by name.
model_dict = {
        'monoexp': monoexp,
        'exp_rise_monoexp_decay': exp_rise_monoexp_decay,
        'biexp': biexp,
        'exp_rise_biexp_decay': exp_rise_biexp_decay
}

def fit_time_trace(fit_model, delay_axis, time_trace, p0, bounds, convolve=False, sigma_IRF=None):
    """
    Fit a time trace using a specified model, optionally convolved with an IRF.

    Parameters:
    - fit_model (str): Name of the model ('monoexp', 'exp_rise_monoexp_decay',
      'biexp', 'exp_rise_biexp_decay' — must be a key of `model_dict`).
    - delay_axis (array): Time delay values
    - time_trace (array): Measured time trace
    - p0 (tuple/list): Initial guess for fit parameters
    - bounds (2-tuple): Bounds for fit parameters ((lower_bounds), (upper_bounds))
    - convolve (bool): Whether to convolve the model with an IRF
    - sigma_IRF (float): Width of the Gaussian IRF (if convolve=True)

    Returns:
    - popt: Optimal parameters from curve_fit
    - pcov: Covariance of the parameters
    - fit_curve: Evaluated fit curve

    Raises
    ------
    ValueError
        If `fit_model` is not a recognized key of `model_dict`, or if
        `convolve=True` but `sigma_IRF` is not provided.
    """

    if fit_model not in model_dict:
        raise ValueError(f"Unsupported model: {fit_model}")

    base_model = model_dict[fit_model]

    if convolve:
        if sigma_IRF is None:
            raise ValueError("sigma_IRF must be provided if convolve=True")
        def model_func(t, *params):
            return convolved_signal(t, base_model, sigma_IRF, *params)
    else:
        model_func = base_model

    # NOTE: model_func is reassigned here, superseding the definition
    # just above — the convolved model actually used is the one built
    # by `make_convolved_model` (precomputed IRF/padding), not the
    # `convolved_signal`-based closure defined a few lines up.
    if convolve:
        model_func = make_convolved_model(base_model, delay_axis, sigma_IRF)
    else:
        model_func = base_model

    popt, pcov = curve_fit(model_func, delay_axis, time_trace, p0=p0, bounds=bounds)
    fit_curve = model_func(delay_axis, *popt)

    return popt, pcov, fit_curve

import numpy as np

def print_fit_results(model_name, popt, pcov):
    """
    Pretty-print fitted parameters (+/- 1-sigma uncertainty from the
    fit covariance matrix) for a named model, and build a short
    LaTeX-formatted label string suitable for annotating a plot legend.

    Parameters
    ----------
    model_name : str
        One of 'monoexp', 'biexp', 'exp_rise_monoexp_decay',
        'exp_rise_biexp_decay' (must be a key of the local
        `model_param_names` mapping).
    popt : array
        Fitted parameter values, in the order defined for `model_name`
        in `model_param_names`.
    pcov : 2D array
        Covariance matrix from `curve_fit`; parameter uncertainties are
        `sqrt(diag(pcov))`.

    Returns
    -------
    params_list : dict
        Mapping of parameter name -> fitted value, plus an "errors" key
        mapping parameter name -> 1-sigma uncertainty.
    plot_label : str
        A short, model-specific LaTeX/raw-string label (e.g. showing
        tau_rise in fs and decay times in ps) suitable for a legend.

    Side Effects
    ------------
    Prints a formatted table of parameter values +/- uncertainties.

    Raises
    ------
    ValueError
        If `model_name` is not recognized.
    """

    def build_param_list(popt, perr, param_names):
        
        return {
            name: val for name, val in zip(param_names, popt)
        } | {
            "errors": {name: err for name, err in zip(param_names, perr)}
        }

    model_param_names = {
        'monoexp': ['A', 'tau_decay1'],
        'biexp': ['A', 'tau_decay1', 'B', 'tau_decay2'],
        'exp_rise_monoexp_decay': ["A", 'tau_rise', 'tau_decay1'],
        'exp_rise_biexp_decay': ['A', 'tau_rise', 'D', 'tau_decay1', 'tau_decay2']
        # Add more models here as needed
    }

    if model_name not in model_param_names:
        raise ValueError(f"Unsupported model: {model_name}")

    param_names = model_param_names[model_name]
    errors = np.sqrt(np.diag(pcov))

    params_list = build_param_list(popt, errors, param_names)

    if model_name == 'monoexp':
        plot_label = fr"$\tau_{1}$ = {params_list['tau_decay1']:.0f} fs"
    elif model_name == 'exp_rise_monoexp_decay':
        plot_label = fr"$\tau_{{r}}$ = {params_list['tau_rise']:.0f} fs, $\tau_{1}$ = {params_list['tau_decay1']/1000:.1f} ps"
    elif model_name == 'biexp':
        plot_label = fr"$\tau_{1}$ = {params_list['tau_decay1']:.0f} fs, $\tau_{2}$ = {params_list['tau_decay2']/1000:.1f} ps"
    elif model_name == 'exp_rise_biexp_decay':
        plot_label = fr"$\tau_{{r}}$ = {params_list['tau_rise']:.0f} fs, $\tau_{1}$ = {params_list['tau_decay1']/1000:.1f} ps, $\tau_{2}$ = {params_list['tau_decay2']/1000:.1f} ps"

    print(f"\nFit Results for model: {model_name}")
    print("-" * 40)
    for name, val, err in zip(param_names, popt, errors):
        print(f"{name:10s} = {val:10.4f} ± {err:7.4f}")
    print("-" * 40)
    
    return (params_list, plot_label)

#%% ==========================================================================
# SECTION 4: FOURIER / MOMENTUM-SPACE ANALYSIS
# Windowing + 2D FFT of a momentum map to obtain a real-space
# wavefunction-intensity distribution |Psi(x,y)|^2 (e.g. for estimating
# an exciton/wavefunction spatial extent from its momentum-space image),
# plus a couple of general-purpose peak-shape functions used in fits.
# =============================================================================

def window_MM(kspace_frame, kx, ky, kx_int, ky_int, ax_kx, ax_ky, dkx, win_type, alpha, fwhm):
    """
    Symmetrize a momentum map and apply an apodization ("windowing")
    function prior to Fourier transforming it (see `FFT_MM`). Windowing
    suppresses edge/ringing artifacts in the FFT and lets you isolate a
    specific (kx, ky) region of interest.

    Parameters
    ----------
    kspace_frame : xr.DataArray
        2D momentum map with dims ("ky", "kx") (matching `ax_ky`,
        `ax_kx` coordinates).
    kx, ky : float
        Center of the region of interest to window around.
    kx_int, ky_int : float
        Full widths of the region of interest along kx and ky.
    ax_kx, ax_ky : array-like / xr.DataArray coords
        Coordinate axes for kx and ky.
    dkx : float
        kx pixel spacing, used (together with `fwhm`) to compute the
        deconvolution kernel width in pixels (`fwhm_pixel`, `sigma`) —
        NOTE: these are currently computed but not actually used, since
        the Gaussian-deconvolution code block below is commented out.
    win_type : {'gaussian', 1, 'square', 'tukey, square'}
        Type of window to apply:
          - 'gaussian': 1D Gaussian window along kx only, outer-producted
            with a boxcar along ky.
          - 1: 2D Tukey window (Tukey along both kx and ky).
          - 'square': 2D boxcar (hard rectangular) window.
          - 'tukey, square': Tukey along ky, boxcar along kx.
    alpha : float
        Tukey window shape parameter (0=boxcar, 1=Hann), used for the
        ky-axis Tukey window (and reused as the Gaussian std for
        win_type='gaussian'). The kx-axis Tukey window in the '1' case
        uses a hard-coded alpha of 0.1 regardless of this argument.
    fwhm : float
        Full-width-half-max (in kx units) of an assumed Gaussian
        momentum-broadening kernel; see note re: `dkx` above (kept for
        API compatibility, not currently applied to the data).

    Returns
    -------
    kspace_frame_sym : xr.DataArray
        Symmetrized (about ky=0, i.e. mirrored along the ky axis and
        averaged with the original) momentum map, unwindowed.
    kspace_frame_win : xr.DataArray or ndarray
        Original (unsymmetrized) momentum map multiplied by the window.
    kspace_frame_sym_win : xr.DataArray or ndarray
        Symmetrized momentum map multiplied by the window.
    window : ndarray or xr.DataArray
        The window itself, normalized by its own max value.
    """
    ### Deconvolve k-space momentum broadening, Gaussian with FWHM 0.063A-1
    fwhm_pixel = fwhm/dkx
    sigma = fwhm_pixel/2.355
    # gaussian_kx = signal.gaussian(len(ax_kx), std = sigma)
    # gaussian_kx = gaussian_kx/np.max(gaussian_kx)
    # gaussian_ky = signal.gaussian(len(ax_ky), std = sigma)
    # gaussian_ky = gaussian_ky/np.max(gaussian_ky)
    
    # gaussian_kxky = np.outer(gaussian_kx, gaussian_ky)
    # gaussian_kxky = gaussian_kxky/np.max(gaussian_kxky)
    # gaussian_kxky = np.outer(gaussian_kx, gaussian_ky)
    #kx_cut_deconv = signal.deconvolve(kx_cut, gaussian_kx)
    
    ### Symmetrize Data (mirror along kx axis and average with original)
    #kspace_frame_sym = xr.DataArray(np.zeros(kspace_frame.shape), coords = {"ky": ax_kx, "kx": ax_ky})
    kspace_frame_ = kspace_frame.values
    kspace_frame_rev = kspace_frame_[:,::-1]
    
    kspace_frame_sym = kspace_frame_ + kspace_frame_rev
    kspace_frame_sym =  kspace_frame_sym/2
    kspace_frame_sym = xr.DataArray(kspace_frame_sym, coords = {"ky": ax_ky, "kx": ax_kx})

    ### Generate the Windows to Apodize the signal
    # Find pixel indices bounding the (kx,ky) region of interest
    k_x_i = np.abs(ax_kx.values-(kx-kx_int/2)).argmin()
    k_x_f = np.abs(ax_kx.values-(kx+kx_int/2)).argmin()
    k_y_i = np.abs(ax_ky.values-(ky-ky_int/2)).argmin()
    k_y_f = np.abs(ax_ky.values-(ky+ky_int/2)).argmin()
    #I_res.indexes["kx"].get_indexer([kx-kx_int/2], method = 'nearest')[0]
    
    # kx Axis
    win_1_tuk = np.zeros(kspace_frame.shape[0])
    win_1_box = np.zeros(kspace_frame.shape[0])

    tuk_1 = signal.windows.tukey(k_x_f-k_x_i, alpha = 0.1)
    box_1 = signal.windows.boxcar(k_x_f-k_x_i)
    win_1_tuk[k_x_i:k_x_f] = tuk_1
    win_1_box[k_x_i:k_x_f] = box_1

    # ky Axis
    win_2_tuk = np.zeros(kspace_frame.shape[1])
    win_2_box = np.zeros(kspace_frame.shape[1])

    tuk_2 = signal.windows.tukey(k_y_f-k_y_i, alpha = alpha)
    box_2 = signal.windows.boxcar(k_y_f-k_y_i)
    win_2_tuk[k_y_i:k_y_f] = tuk_2
    win_2_box[k_y_i:k_y_f] = box_2

    # Combine to (kx, ky) Window
    window_2D_tukey = np.outer(win_2_tuk, win_1_tuk) # 2D tukey
    window_2D_box = np.outer(win_2_box, win_1_box) # 2D Square Window
    window_tukey_box = np.outer(win_2_tuk, win_1_box) # Tukey + Box

    if win_type == 'gaussian':
        win_1_gauss = np.zeros(kspace_frame.shape[0])
        gaus_1 = signal.windows.gaussian(k_x_f-k_x_i, alpha)
        win_1_gauss[k_x_i:k_x_f] = gaus_1
        window_2D_gaussian = np.outer(win_1_gauss, win_2_box)
        kspace_window = window_2D_gaussian
        
    # 2D Tukey    
    if win_type == 1:
        kspace_window = xr.DataArray(window_2D_tukey, coords = {"ky": ax_ky, "kx": ax_kx}, dims = ["ky", "kx"])

    if win_type == 'square':
        kspace_window = window_2D_box

    if win_type == 'tukey, square':
        kspace_window = xr.DataArray(window_tukey_box, coords = {"ky": ax_ky, "kx": ax_kx}, dims = ["ky", "kx"])

    kspace_frame_sym_win = kspace_frame_sym*kspace_window
    kspace_frame_win = kspace_frame*(kspace_window)
        
    return kspace_frame_sym, kspace_frame_win, kspace_frame_sym_win, kspace_window/np.max(kspace_window)

def FFT_MM(MM_frame, zeropad, dkx, ax_kx, ax_ky):
    """
    Compute the 2D FFT of the square-root of a (windowed) momentum map
    intensity — i.e. treat sqrt(I(kx,ky)) as the photoemission
    wavefunction amplitude Psi(kx,ky), and Fourier transform it to
    obtain the corresponding real-space amplitude/intensity,
    Psi(x,y) / |Psi(x,y)|^2. Also computes simple 1D real-space
    radial-extent metrics (half-width-at-half-max and the peak of an
    r-weighted radial distribution) along the x and y cuts through the
    origin.

    Parameters
    ----------
    MM_frame : xr.DataArray
        2D momentum-map intensity (kx, ky), e.g. the (possibly windowed
        and/or symmetrized) output of `window_MM`. Negative values are
        masked out (treated as invalid) before taking the square root.
    zeropad : int
        Size of the zero-padded FFT grid along each axis (`zplength`);
        larger values give finer sampling of the resulting real-space
        axis (interpolation only — does not add resolution).
    dkx : float
        kx (and assumed ky) pixel spacing, used to build the conjugate
        real-space axis via `np.fft.fftfreq`.
    ax_kx, ax_ky : unused
        Accepted but not used in the current implementation (the
        function derives its own r_axis internally rather than using
        these).

    Returns
    -------
    r_axis : ndarray
        1D real-space axis (in nm) shared by both x and y directions of
        the FFT output.
    I_xy : xr.DataArray
        2D real-space intensity |Psi(x,y)|^2, normalized to max 1, with
        dims ("y", "x") over `r_axis`.
    x_cut, y_cut : xr.DataArray
        1D cuts of I_xy through x=0 / y=0 respectively (each normalized
        to its own max).
    x_rad_hwhm, y_rad_hwhm : float
        Real-space half-width-at-half-max (in nm) of `x_cut`/`y_cut`,
        found on the positive-r side only (search window: pixel
        zplength/2 - 10 to +200 for x, to end for y).
    x_brad, y_brad : float
        Location (in nm, positive-r side) of the peak of the
        r-weighted radial distribution r*|Psi(r)|^2 along x and y
        respectively — a common way to define a characteristic
        "wavefunction radius" that de-weights the (integrable but
        singular-looking) r=0 region.

    Notes
    -----
    Several alternative real-space axis definitions and kx/ky-cut
    extraction lines are present but commented out in the source,
    reflecting earlier iterations of this analysis; only the active
    (uncommented) code path is executed.
    """
 
    I_MM = MM_frame.where(MM_frame >= 0)

    ### Define real-space axis for FFT
    # Shuo Method ?
    #N = 1 #(zplength)Fs
    #Fs = 1/((2*np.max(ax_kx.values))/len(ax_kx.values))
    #r_axis = np.arange(0,zplength)*Fs/1
    #r_axis = r_axis - (np.max(r_axis)/2)
    #r_axis = r_axis/(1*zplength)

    k_step = dkx
    zplength = zeropad #5*k_length+1
    max_r = 1/(2*k_step)
    r_axis = np.linspace(-max_r, max_r, num = zplength)
    r_axis = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(zplength, d=dkx)) #Include 2pi factor
    r_axis = 0.1 * r_axis # Covnert to nm from Angstrom

    ### Do the FFT operations: |Psi(kx,ky)|^2 --> |Psi(x,y)|^2
    I_MM = I_MM/np.max(I_MM) # |Psi(kx,ky)|^2
    root_I_MM = np.sqrt(I_MM) # Psi(kx,ky)

    fft_frame = np.fft.fft2(root_I_MM, [zplength, zplength])
    fft_frame = np.fft.fftshift(fft_frame, axes = (0,1))
    fft_frame = np.abs(fft_frame) # Psi(rx,ry)
    psi_xy = xr.DataArray(fft_frame, coords = {"y": r_axis, "x": r_axis}) #Extracted intrinsic peak after deconv. k-space resolutation

    I_xy = np.square((fft_frame))
    I_xy = I_xy/np.max(I_xy) # Psi(rx,ry)|^2
    I_xy = xr.DataArray(I_xy, coords = {"y": r_axis, "x": r_axis}) #Extracted intrinsic peak after deconv. k-space resolutation

    ### Take kx and ky cuts
    #kx_cut = I_MM.loc[{"ky":slice(0-.05,0+.05)}].mean(dim="ky")
    #ky_cut = I_MM.loc[{"kx":slice(X/2-.05,X/2+.05)}].mean(dim="kx")
    #kx_cut = kx_cut/np.max(kx_cut)
    #ky_cut = ky_cut/np.max(ky_cut)

    ### real space I_xy = Psi*^2 cuts along x and y
    x_cut = I_xy.loc[{"y":slice(0)}].mean(dim='y')
    y_cut = I_xy.loc[{"x":slice(0)}].mean(dim='x')
    x_cut = x_cut/np.max(x_cut)
    y_cut = y_cut/np.max(y_cut)

    ### From the Half-Width at Half-Max

    x_rad_hwhm = (np.abs(x_cut[int(zplength/2)-10:int(zplength/2)+200] - 0.5)).argmin()
    x_rad_hwhm = int(zplength/2)-10 + x_rad_hwhm
    x_rad_hwhm = r_axis[x_rad_hwhm]

    y_rad_hwhm = (np.abs(y_cut[int(zplength/2)-10:] - 0.5)).argmin()
    y_rad_hwhm = int(zplength/2)-10 + y_rad_hwhm
    y_rad_hwhm = r_axis[y_rad_hwhm]

    ### r-weighted distribution / 2D Radial Distribution ~ r*|Psi(r)|^2

    x_rad_dist = np.abs(r_axis) * x_cut
    y_rad_dist = np.abs(r_axis) * y_cut
    x_rad_dist = x_rad_dist / np.max(x_rad_dist)
    y_rad_dist = y_rad_dist / np.max(y_rad_dist)

    x_brad = (x_rad_dist[int(zplength/2)-10:int(zplength/2)+100]).argmax().values
    y_brad = (y_rad_dist[int(zplength/2)-10:int(zplength/2)+100]).argmax().values

    x_brad = r_axis[int(zplength/2)-10 + x_brad]
    y_brad = r_axis[int(zplength/2)-10 + y_brad]

    return r_axis, I_xy, x_cut, y_cut, x_rad_hwhm, y_rad_hwhm, x_brad, y_brad
    
def lorentzian(x, amp_1, mean_1, stddev_1, offset):
    """
    Single Lorentzian peak: amp_1 / (1 + ((x - mean_1)/(stddev_1/2))^2) + offset.

    Parameters
    ----------
    x : array
    amp_1 : float
        Peak amplitude (above `offset`).
    mean_1 : float
        Peak center.
    stddev_1 : float
        Full-width-at-half-max (note: despite the name "stddev", this
        parameter is the FWHM, since the half-width used in the
        Lorentzian denominator is `stddev_1/2`).
    offset : float
        Constant baseline offset.
    """
    b = (x - mean_1)/(stddev_1/2)
    l1 = amp_1/(1+b**2) + offset
    
    return l1
    
def gaussian(x, amp_1, mean_1, stddev_1, offset):
    """
    Single Gaussian peak: amp_1 * exp(-0.5*((x-mean_1)/stddev_1)^2) + offset.

    Parameters
    ----------
    x : array
    amp_1 : float
        Peak amplitude (above `offset`).
    mean_1 : float
        Peak center.
    stddev_1 : float
        Gaussian standard deviation.
    offset : float
        Constant baseline offset.
    """
    g1 = amp_1 * np.exp(-0.5*((x - mean_1) / stddev_1)**2)+offset
    
    return g1

def two_gaussians(x, amp_1, amp_2, mean_1, mean_2, stddev_1, stddev_2, offset):
    """
    Sum of two Gaussian peaks sharing a single constant offset:
    amp_1*exp(-0.5*((x-mean_1)/stddev_1)^2) + amp_2*exp(-0.5*((x-mean_2)/stddev_2)^2) + offset.
    """
    g1 = amp_1 * np.exp(-0.5*((x - mean_1) / stddev_1)**2)
    g2 = amp_2 * np.exp(-0.5*((x - mean_2) / stddev_2)**2)
    
    g = g1 + g2 + offset
    return g

#%% ==========================================================================
# MODULE-LEVEL CONSTANTS
# Default colormaps used throughout the plotting functions above.
# =============================================================================

# Sequential colormap: white fading into 'viridis' (with its darkest
# ~22% trimmed), used as the default for absolute-intensity plots.
cmap_LTL = custom_colormap('viridis', 0.2)

# Diverging colormap for pump-induced-change ("difference") plots:
# reversed 'Blues' for negative values, cmap_LTL for positive values.
cmap_LTL2 = create_custom_diverging_colormap('Blues', 'viridis')
