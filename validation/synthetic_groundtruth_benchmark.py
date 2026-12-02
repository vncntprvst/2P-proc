"""Ground-truth benchmark of the z-correction methods on a synthetic recording.

A trial-structured movie is rendered from a real z-stack under a known, per-pixel z-motion
whose statistics come from a real recording (D1M2 08292026 run1): stimulus-locked jumps whose
size varies across the field as measured per patch, fixed per-patch depth offsets, slow drift,
spontaneous jumps and trial-to-trial variability. Somata found in the z-stack get known
GCaMP activity (responders whose responses overlap the z-jump, suppressed cells, spontaneous
events), attenuated by defocus. With --noise-model, the movie has the real movie's brightness
(the z-stack is recorded brighter) and its noise: the variance-mean relation of the registered
movie and the correlation of the noise between neighbouring pixels. With --static-residual, every
frame also gets the part of the real mean image that the z-stack does not explain, so the movie
correlates with the z-stack as weakly as the real one.

The pipeline's own functions then estimate the z-position (compute_zcorrel), the per-patch
depth profiles (patch_depth_profiles), the depth weights (select_patch_depths) and the per-ROI
F_anat traces (roi_f_anat_traces); the per-ROI correction is the pipeline's (run_roi_zcorr):
run-mean ΔF/F, OLS slope, subtraction. Methods compared on the same ROIs:

  none          no correction
  rigid_zpos    MATLAB 'rigid' path: quadratic fit of ΔF/F on the global z-position
  one_depth     F_anat from the z-stack plane at the global z-position, for every patch
  matlab_ref    argmax F_anat, 3-frame moving mean (MATLAB analysis)
  argmax        argmax F_anat, no smoothing (pipeline default)
  soft          soft depth, beta 200, +/-8 planes (pipeline option)
  auto          pipeline auto mode (argmax or soft 400/200/100, chosen on held-out z-events)
  oracle        F_anat from the TRUE per-pixel depth (upper bound for this correction model)

Ground-truth metrics (noise is known, so it is removed from the errors):
  artifact_left    non-responders: power of the trial-averaged residual (corrected - truth)
                   around the stimulus, relative to no correction (0 is best)
  artifact_left_all  same over whole traces, all ROIs
  response_ratio   responders: corrected / true trial-averaged response amplitude (1 is best)
  false_pos        non-responders called significantly excited / suppressed at the z-jump
                   (Wilcoxon over the trials of the strongest stimulus, Bonferroni p < 0.01,
                   as in the real-data report)
  true_pos         responders called excited (suppressed cells called suppressed)
  depth_rmse       per patch and frame, estimated vs true depth (planes)
The real-data metrics (trial z-dependence, z-locked residual, injected signal kept) are also
computed with real_zcorr_benchmark.evaluate, to check that they track the ground truth.

Usage
-----
    # once: per-patch motion maps from a real recording (fanat_variants profiles)
    python validation/synthetic_groundtruth_benchmark.py maps <fanat_profiles.npz> --out maps.npz
    # one synthetic recording
    python validation/synthetic_groundtruth_benchmark.py run --zstack <ZSeries dir> --maps maps.npz \
        --out DIR [--seed 0] [--scenario realistic|rigid] [--amp-scale 1] [--downsample 1] \
        [--n-trials 100] [--check-pipeline]
    # brightness and noise of the real movie, for run --noise-model
    python validation/synthetic_groundtruth_benchmark.py noise-model <real export> --zstack <ZSeries dir> \
        --maps maps.npz --out noise_model.json
    # real mean-image structure that the z-stack does not explain, for run --static-residual
    python validation/synthetic_groundtruth_benchmark.py static-residual <real export> \
        --zstack <ZSeries dir> --maps maps.npz --out static_residual.npz
    # pool recordings by scenario (mean, SD, range over seeds; paired method differences)
    python validation/synthetic_groundtruth_benchmark.py aggregate DIR [DIR ...] --out aggregate
    # size of the z-artifact per ROI, real recording vs synthetic ones
    python validation/synthetic_groundtruth_benchmark.py compare-real <real export> DIR [DIR ...] \
        --out realism.json
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, uniform_filter1d
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

FR = 20.0
NF = 80  # frames per trial
STIM = 20  # stimulus onset frame (1 s)
N_LEVEL = 5
LEVEL_GAIN = np.array([0.5, 0.75, 1.0, 1.25, 1.5])  # z-jump size per stimulus level (mean 1)
# Brightness and noise of the synthetic movie. The default reproduces the first runs (movie at
# the z-stack's brightness, independent pixel noise); `noise-model` measures the real values.
DEFAULT_NOISE = dict(movie_scale=1.0, movie_offset=0.0, gain=244.6, offset=13.8, corr_x=0.0,
                     corr_y=0.0)
UM_PER_PX = 1.45


# ──────────────────────────────────────────────────────────────────────────────
# Motion maps from a real recording
# ──────────────────────────────────────────────────────────────────────────────


def derive_maps(profiles_file, out, beta=200.0, half=8):
    """Per-patch trial kernel of the soft expected depth and per-patch depth offset."""
    d = np.load(profiles_file, mmap_mode="r")
    r = np.asarray(d["r"], np.float32)
    zpos = np.asarray(d["zpos"]).astype(int)
    lims = np.asarray(d["lims"])
    T, P, Nz = r.shape
    s = gaussian_filter1d(r**2, 1, axis=2)
    zq = np.zeros((T, P), np.float32)
    for t in range(T):
        lo, hi = max(zpos[t] - half, 0), min(zpos[t] + half + 1, Nz)
        x = beta * s[t, :, lo:hi]
        e = np.exp(x - x.max(1, keepdims=True))
        zq[t] = (e / e.sum(1, keepdims=True) * np.arange(lo, hi)).sum(1)
    zt = zq.reshape(-1, NF, P)
    kernel = (zt - zt[:, : STIM - 2].mean(1, keepdims=True)).mean(0)  # (NF, P)
    offset = (zq - zpos[:, None]).mean(0)  # (P,)
    centers = np.stack([(lims[:, 0] + lims[:, 1]) / 2, (lims[:, 2] + lims[:, 3]) / 2], 1)
    stats = motion_stats(zq, zpos)
    print(json.dumps(stats, indent=1))
    np.savez(out, kernel=kernel.astype(np.float32), offset=offset.astype(np.float32),
             stats=json.dumps(stats),
             centers=centers.astype(np.float32), shape=np.array([765, 765]),
             source=str(profiles_file), z_mean=float(zpos.mean()))
    print(f"maps: kernel {kernel.shape}, jump per patch median {np.median(kernel[27:31].mean(0)):.2f}")


def patch_map_to_pixels(values, centers, shape, out_shape):
    """Patch-centre values (..., P) on the real 765 px grid -> smooth pixel maps (..., H, W)."""
    ys, xs = np.unique(centers[:, 0]), np.unique(centers[:, 1])
    iy = np.searchsorted(ys, centers[:, 0])
    ix = np.searchsorted(xs, centers[:, 1])
    H, W = out_shape
    py = np.arange(H) * shape[0] / H + shape[0] / H / 2 - 0.5
    px = np.arange(W) * shape[1] / W + shape[1] / W / 2 - 0.5
    gy = np.interp(py, ys, np.arange(len(ys)))
    gx = np.interp(px, xs, np.arange(len(xs)))
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    vals = np.asarray(values, np.float32)
    flat = vals.reshape(-1, vals.shape[-1])
    out = np.empty((flat.shape[0], H, W), np.float32)
    for k, v in enumerate(flat):
        grid = np.full((len(ys), len(xs)), np.nan, np.float32)
        grid[iy, ix] = v
        if np.isnan(grid).any():  # missing border patches: nearest filled value
            from scipy.ndimage import distance_transform_edt

            idx = distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True)
            grid = grid[tuple(idx)]
        out[k] = map_coordinates(grid, [GY, GX], order=3, mode="nearest")
    return out.reshape(vals.shape[:-1] + (H, W))


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic recording
# ──────────────────────────────────────────────────────────────────────────────


def stim_sequence(n_trials, rng):
    """Blocks of the 5 levels in random order (as rand_stim_seq x rand_rep)."""
    reps = int(np.ceil(n_trials / N_LEVEL))
    seq = np.concatenate([rng.permutation(N_LEVEL) + 1 for _ in range(reps)])
    return seq[:n_trials]


def gcamp(n, tau_decay, tau_rise=0.03):
    t = np.arange(n) / FR
    k = np.exp(-t / tau_decay) - np.exp(-t / tau_rise)
    return k / k.max()


def motion_stats(zq, zpos):
    """Statistics of per-patch depth (T, P) used to match synthetic motion to a real recording."""
    zpos = np.asarray(zpos, float)
    P = zq.shape[1]
    zt = zq.reshape(-1, NF, P)
    jump = zt[:, 28:31].mean(1) - zt[:, 10:19].mean(1)  # (trials, P)
    g = zpos.reshape(-1, NF)
    gj = g[:, 28:31].mean(1) - g[:, 10:19].mean(1)
    off = (zq - zpos[:, None]).mean(0)
    rel = jump - jump.mean(1, keepdims=True)
    return dict(
        jump_patch_median=float(np.median(jump.mean(0))),
        jump_patch_p5_p95=[float(np.percentile(jump.mean(0), 5)), float(np.percentile(jump.mean(0), 95))],
        jump_global_mean=float(gj.mean()), jump_global_sd_trials=float(gj.std()),
        jump_across_patch_sd_within_trial=float(rel.std(1).mean()),
        jump_map_odd_even_r=float(np.corrcoef(jump[::2].mean(0), jump[1::2].mean(0))[0, 1]),
        offset_sd=float(off.std()),
        residual_sd=float((zq - zpos[:, None] - off).std()),
        prestim_across_patch_sd=float(zt[:, 10:19].std(2).mean()),
    )


def make_motion(maps, H, W, n_trials, levels, scenario, amp_scale, z0, rng, trial_map_sd=0.0,
                nr_sd=0.3):
    """Components of z(t, y, x) = z0 + offset + drift + a_k (1 + s e_k(y, x)) K(tau) + spont
    + nonrigid noise, with e_k a smooth unit-SD map drawn per trial (the spatial pattern of the
    stimulus-locked jump changes from trial to trial)."""
    T = n_trials * NF
    K = patch_map_to_pixels(maps["kernel"], maps["centers"], maps["shape"], (H, W))  # (NF, H, W)
    off = patch_map_to_pixels(maps["offset"], maps["centers"], maps["shape"], (H, W))
    if scenario == "rigid":
        K = np.broadcast_to(K.mean((1, 2), keepdims=True), K.shape).copy()
        off[:] = 0
    K *= amp_scale
    a = LEVEL_GAIN[levels - 1] * rng.gamma(3.0, 1 / 3.0, n_trials)  # per-trial jump size
    drift = gaussian_filter1d(rng.standard_normal(T), min(600, T / 4))
    drift -= drift.mean()
    drift *= 0.8 / (drift.std() + 1e-12)
    spont = np.zeros(T)
    ev = np.flatnonzero(rng.random(T) < 1 / (60 * FR))
    kern = np.exp(-np.arange(200) / FR)  # 1 s decay
    for e in ev:
        n = min(200, T - e)
        spont[e : e + n] += rng.normal(0, 1.2) * kern[:n]
    gy, gx = 6, 6
    nr = np.zeros((T, gy, gx), np.float32)
    if scenario != "rigid" and nr_sd > 0:
        nr = gaussian_filter(rng.standard_normal((T, gy, gx)), (4, 1, 1)).astype(np.float32)
        nr *= nr_sd / (nr.std() + 1e-12)
    tm = np.zeros((n_trials, gy, gx), np.float32)
    if scenario != "rigid" and trial_map_sd > 0:
        tm = gaussian_filter(rng.standard_normal((n_trials, gy, gx)), (0, 1, 1)).astype(np.float32)
        tm *= trial_map_sd / (tm.std() + 1e-12)
    return dict(K=K.astype(np.float32), off=off.astype(np.float32), a=a.astype(np.float32),
                drift=drift.astype(np.float32), spont=spont.astype(np.float32), nr=nr, tm=tm,
                z0=float(z0), n_trials=n_trials)


def _upsample(grid, H, W):
    gy, gx = grid.shape
    cy = np.linspace(0, gy - 1, H)
    cx = np.linspace(0, gx - 1, W)
    return map_coordinates(grid, np.meshgrid(cy, cx, indexing="ij"), order=1)


def z_field(m, t, H, W, nz):
    k, tau = divmod(t, NF)
    gain = m["a"][k]
    if np.any(m["tm"][k]):
        gain = gain * (1 + _upsample(m["tm"][k], H, W))
    z = m["z0"] + m["off"] + m["drift"][t] + m["spont"][t] + gain * m["K"][tau]
    if np.any(m["nr"]):
        z = z + _upsample(m["nr"][t], H, W)
    return np.clip(z, 0, nz - 1.001).astype(np.float32)


def sample_volume(V, z):
    """Linear interpolation of V (Nz, H, W) at per-pixel depth z (H, W)."""
    i0 = np.floor(z).astype(np.intp)
    f = z - i0
    H, W = z.shape
    yy, xx = np.ogrid[:H, :W]
    return V[i0, yy, xx] * (1 - f) + V[i0 + 1, yy, xx] * f


def _kernel_weight(r):
    """Weight k of a [k, 1, k] filter whose output has neighbour correlation r (r < 0.7)."""
    return 0.0 if r <= 0 else (1 - np.sqrt(1 - 2 * r**2)) / (2 * r)


def correlated_noise(rng, shape, corr_x, corr_y):
    """Unit-variance Gaussian noise (..., H, W) with neighbour correlations corr_x (along a line)
    and corr_y (between lines), as in the registered real movie."""
    from scipy.ndimage import correlate1d

    x = rng.standard_normal(shape, dtype=np.float32)
    norm = 1.0
    for axis, r in ((-1, corr_x), (-2, corr_y)):
        k = _kernel_weight(r)
        if k > 0:
            x = correlate1d(x, np.array([k, 1, k], np.float32), axis=axis, mode="reflect")
            norm *= 1 + 2 * k**2
    return x / np.float32(np.sqrt(norm))


def make_cells(V, focal, n_cells, ds, rng):
    """Somata in the resting image at the local focal depth; each cell's depth is the plane
    (within +/-4 of focus) where its 3D blob response peaks. ROI pixel sets and footprints."""
    from skimage.feature import peak_local_max

    nz, H, W = V.shape
    s1, s2 = 3.0 / ds, 6.0 / ds
    img = sample_volume(V, np.clip(focal, 0, nz - 1.001))
    dog = gaussian_filter(img, s1) - gaussian_filter(img, s2)
    yx = peak_local_max(dog, min_distance=max(2, round(7 / ds)), exclude_border=max(3, round(12 / ds)),
                        threshold_rel=0.05)
    yx = yx[np.argsort(dog[tuple(yx.T)])[::-1][:n_cells]]
    dog3 = gaussian_filter(V, (1.0, s1, s1)) - gaussian_filter(V, (2.0, s2, s2))
    zc = []
    for y, x in yx:
        f = int(round(focal[y, x]))
        zs = np.arange(max(f - 4, 0), min(f + 5, nz))
        zc.append(zs[np.argmax(dog3[zs, y, x])])
    c = np.column_stack([zc, yx]).astype(int)
    rad, sig = 4.5 / ds, 2.5 / ds
    r = int(np.ceil(3 * sig)) + 1
    yy, xx = np.mgrid[:H, :W]
    # ROI: pixels within rad of the centre, nearest to it (no shared pixels)
    from scipy.spatial import cKDTree

    tree = cKDTree(c[:, 1:])
    dist, owner = tree.query(np.stack([yy.ravel(), xx.ravel()], 1), distance_upper_bound=rad)
    rois = [np.unravel_index(np.flatnonzero(owner == i), (H, W)) for i in range(len(c))]
    keep = np.array([len(p[0]) >= max(4, 0.5 * np.pi * rad**2) for p in rois])
    c = c[keep]
    rois = [p for p, k in zip(rois, keep) if k]
    rows, cols, vals = [], [], []
    for i, (zc, yc, xc) in enumerate(c):
        y0, y1, x0, x1 = max(yc - r, 0), min(yc + r + 1, H), max(xc - r, 0), min(xc + r + 1, W)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        fp = np.exp(-0.5 * ((gy - yc) ** 2 + (gx - xc) ** 2) / sig**2)
        rows.append((gy * W + gx).ravel())
        cols.append(np.full(fp.size, i))
        vals.append(fp.ravel())
    footprints = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(H * W, len(c)), dtype=np.float32)
    return c, rois, footprints


def make_activity(n, n_trials, levels, rng):
    """True ΔF/F (in focus) per cell, and the cell class: 1 excited, -1 suppressed, 0 none."""
    T = n_trials * NF
    cls = np.zeros(n, int)
    u = rng.random(n)
    cls[u < 0.30] = 1
    cls[(u >= 0.30) & (u < 0.35)] = -1
    dff = np.zeros((n, T), np.float32)
    # spontaneous events
    k_sp = gcamp(60, 0.3)
    S = (rng.random((n, T)) < 0.05 / FR) * rng.lognormal(np.log(0.3), 0.5, (n, T))
    for i in range(n):
        dff[i] = np.convolve(S[i], k_sp)[:T]
    # stimulus responses, onsets 0.1-0.6 s after the stimulus (overlapping the z-jump)
    gain = rng.lognormal(np.log(0.6), 0.5, n)
    lat = rng.integers(STIM + 2, STIM + 13, n)
    tau = rng.uniform(0.3, 0.8, n)
    for i in np.flatnonzero(cls != 0):
        k = gcamp(NF - lat[i], tau[i])
        amp = gain[i] * levels / N_LEVEL * rng.lognormal(0, 0.4, n_trials)
        if cls[i] < 0:
            amp = -0.25 * amp
        tr = np.zeros((n_trials, NF), np.float32)
        tr[:, lat[i] :] = amp[:, None] * k[None]
        dff[i] += tr.ravel()
    return dff, cls


def render(V, Vc, motion, cells, footprints, act_dff, rois, lims, ds, rng, mmap_path, nm,
           chunk=400, static=None):
    """Render the movie; returns the movie (T, H, W), ROI traces, ground-truth parts and the
    true depth averaged over each patch (T, P). V is the truth volume at the movie's brightness,
    nm the noise model."""
    nz, H, W = V.shape
    T = motion["n_trials"] * NF
    n_roi = len(rois)
    A = roi_matrix(rois, H, W)  # (HW, n_roi) uniform ROI mean
    bright = V[cells[:, 0], cells[:, 1], cells[:, 2]]  # in-focus soma brightness
    gain = nm["gain"] / ds**2
    movie = np.empty((T, H, W), np.float32)
    mm = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=(H * W, T), order="F")
    F = np.zeros((n_roi, T), np.float64)
    F_act = np.zeros((n_roi, T), np.float64)
    F_noise = np.zeros((n_roi, T), np.float64)
    F_oracle = np.zeros((n_roi, T), np.float64)  # ROI mean of the correction stack at true z
    z_true_patch = np.zeros((T, len(lims)), np.float32)
    roi_pix = [(p[0], p[1]) for p in rois]
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        n = e - s
        anat = np.empty((n, H, W), np.float32)
        zf = np.empty((n, H, W), np.float32)
        for j, t in enumerate(range(s, e)):
            zf[j] = z_field(motion, t, H, W, nz)
            anat[j] = sample_volume(V, zf[j])
            if static is not None:  # structure of the real movie that is not in the z-stack
                anat[j] += static
        # activity: in-focus ΔF/F x soma brightness x axial gain at the cell's local depth
        zc = zf[:, cells[:, 1], cells[:, 2]]  # (n, n_cells)
        axial = np.exp(-0.5 * ((zc - cells[None, :, 0]) / 3.0) ** 2)
        contrib = act_dff[:, s:e].T * bright[None] * axial  # (n, n_cells)
        act = (footprints @ contrib.T).T.reshape(n, H, W).astype(np.float32)
        clean = anat + act
        sd = np.sqrt(gain * np.clip(clean - nm["offset"], 1, None))
        noise = correlated_noise(rng, clean.shape, nm["corr_x"], nm["corr_y"]) * sd
        frames = np.clip(clean + noise, 0, 2**16 - 1)
        noise = frames - clean  # clipping included
        movie[s:e] = frames
        mm[:, s:e] = frames.transpose(0, 2, 1).reshape(n, -1).T  # Fortran-order pixels
        F[:, s:e] = (frames.reshape(n, -1) @ A).T
        F_act[:, s:e] = (act.reshape(n, -1) @ A).T
        F_noise[:, s:e] = (noise.reshape(n, -1) @ A).T
        for i, (yy, xx) in enumerate(roi_pix):
            F_oracle[i, s:e] = sample_roi(Vc, zf[:, yy, xx], yy, xx).mean(1)
        for k, (y0, y1, x0, x1) in enumerate(lims):
            z_true_patch[s:e, k] = zf[:, y0:y1, x0:x1].mean((1, 2))
        print(f"  rendered {e}/{T} frames", flush=True)
    mm.flush()
    del mm
    return movie, dict(F=F, F_act=F_act, F_noise=F_noise, F_oracle=F_oracle), z_true_patch


def sample_roi(Vc, z, yy, xx):
    """Correction stack at per-pixel depth z (n, npix) for pixels (yy, xx)."""
    i0 = np.floor(z).astype(np.intp)
    f = z - i0
    return Vc[i0, yy[None], xx[None]] * (1 - f) + Vc[i0 + 1, yy[None], xx[None]] * f


def roi_matrix(rois, H, W):
    rows = np.concatenate([yy * W + xx for yy, xx in rois])
    cols = np.concatenate([np.full(len(yy), i) for i, (yy, _) in enumerate(rois)])
    vals = np.concatenate([np.full(len(yy), 1 / len(yy), np.float32) for yy, _ in rois])
    return sp.csc_matrix((vals, (rows, cols)), shape=(H * W, len(rois)), dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Correction (pipeline math) and metrics
# ──────────────────────────────────────────────────────────────────────────────


def run_dff(x):
    x0 = x.mean(1, keepdims=True)
    x0[x0 == 0] = 1
    return x / x0 - 1


def correct(dff, F_cell_anat, smoothing=1):
    """run_roi_zcorr: ΔF/F of F_cell_anat (optionally smoothed), OLS slope, subtraction."""
    Fz = F_cell_anat
    if smoothing > 1:
        Fz = uniform_filter1d(Fz, size=smoothing, axis=1, mode="nearest")
    dffz = run_dff(Fz)
    y = dff - dff.mean(1, keepdims=True)
    x = dffz - dffz.mean(1, keepdims=True)
    den = (x**2).sum(1)
    b = np.divide((x * y).sum(1), den, out=np.zeros(len(dff)), where=den != 0)
    return dff - dffz * b[:, None], dffz, b


def rigid_zpos(dff, zpos):
    z = zpos.astype(float)
    A = np.stack([np.ones_like(z), z, z**2], 1)
    coef, *_ = np.linalg.lstsq(A, dff.T, rcond=None)
    return dff - (A @ coef).T


def trial_avg(x, trials=None):
    x3 = x.reshape(len(x), -1, NF)
    return (x3 if trials is None else x3[:, trials]).mean(1)


def detect(x, levels, win=(27, 32), base=(10, 20), alpha=0.01):
    """Wilcoxon over the strongest-stimulus trials of window vs baseline; +1/-1/0 per ROI."""
    x3 = x.reshape(len(x), -1, NF)[:, levels == N_LEVEL]
    d = x3[..., win[0] : win[1]].mean(-1) - x3[..., base[0] : base[1]].mean(-1)
    p = np.array([wilcoxon(v).pvalue if np.any(v) else 1.0 for v in d])
    sig = p < alpha / len(x)
    return np.where(sig, np.sign(np.median(d, 1)), 0).astype(int)


def boot_ci(fn, n, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def ground_truth_metrics(corr, truth, noise_dff, none_art, cls, levels):
    """corr, truth, noise_dff: (n_roi, T) ΔF/F; none_art: uncorrected residual (n_roi, T)."""
    res = corr - truth - noise_dff  # z-artifact left (+ signal removed)
    win = slice(STIM, STIM + 40)  # stimulus to 3 s
    out = {}
    non = cls == 0
    # trial-averaged residual per level, pooled
    ra = np.stack([trial_avg(res, levels == lv)[:, win] for lv in range(1, N_LEVEL + 1)], 1)
    na = np.stack([trial_avg(none_art, levels == lv)[:, win] for lv in range(1, N_LEVEL + 1)], 1)
    pr, pn = (ra**2).sum((1, 2)), (na**2).sum((1, 2))
    idx = np.flatnonzero(non)
    out["artifact_left"] = float(pr[idx].sum() / pn[idx].sum())
    out["artifact_left_ci"] = boot_ci(lambda b: pr[idx[b]].sum() / pn[idx[b]].sum(), len(idx))
    pr_all, pn_all = (res**2).sum(1), (none_art**2).sum(1)
    out["artifact_left_all"] = float(pr_all.sum() / pn_all.sum())
    # responders: amplitude of the strongest-level trial average, corrected vs true
    strong = levels == N_LEVEL
    clean = corr - noise_dff
    ex = np.flatnonzero(cls == 1)
    a_c = trial_avg(clean, strong)[:, win].mean(1) - trial_avg(clean, strong)[:, 10:STIM].mean(1)
    a_t = trial_avg(truth, strong)[:, win].mean(1) - trial_avg(truth, strong)[:, 10:STIM].mean(1)
    ratio = a_c[ex] / a_t[ex]
    out["response_ratio_median"] = float(np.median(ratio))
    out["response_ratio_iqr"] = [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))]
    out["response_abs_err_rel"] = float(np.median(np.abs(a_c[ex] - a_t[ex]) / np.abs(a_t[ex])))
    # trace correlation with truth (noise removed)
    rr = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(clean, truth)])
    out["trace_r_median"] = float(np.nanmedian(rr))
    out["per_roi"] = dict(pr=pr, pn=pn, a_c=a_c, a_t=a_t, trace_r=rr)
    return out


def detection_metrics(x, cls, levels):
    sig = detect(x, levels)
    non, ex, sup = cls == 0, cls == 1, cls == -1
    return dict(fp_excited=int((sig[non] > 0).sum()), fp_suppressed=int((sig[non] < 0).sum()),
                n_non=int(non.sum()), fp_rate=float((sig[non] != 0).mean()),
                tp_excited=float((sig[ex] > 0).mean()), n_excited=int(ex.sum()),
                tp_suppressed=float((sig[sup] < 0).mean()) if sup.any() else float("nan"),
                n_suppressed=int(sup.sum()), calls=sig)


def depth_metrics(r, zpos, zt, nz):
    """RMSE of global, argmax and soft depth vs the true patch-mean depth zt (T, P)."""
    from modules import compute_zcorr as cz

    T, P, _ = r.shape
    planes = np.arange(nz)
    est = {"global": np.repeat(zpos[:, None].astype(np.float32), P, 1)}
    for name, mode, half in [("argmax", "argmax", 5), ("soft", "soft", 8)]:
        e = np.zeros((T, P), np.float32)
        for a in range(0, T, 500):
            q = cz.select_patch_depths(r[a : a + 500], zpos[a : a + 500], half, 1.0, mode, 200.0)
            e[a : a + 500] = q @ planes
        est[name] = e
    out = {}
    tt = zt.reshape(-1, NF, P)
    true_jump = (tt[:, 26:32].mean(1) - tt[:, 10:STIM].mean(1)).mean(0)
    for k, e in est.items():
        et = e.reshape(-1, NF, P)
        jump = (et[:, 26:32].mean(1) - et[:, 10:STIM].mean(1)).mean(0)
        out[k] = dict(rmse=float(np.sqrt(((e - zt) ** 2).mean())),
                      bias=float((e - zt).mean()),
                      jump_map_r=float(np.corrcoef(jump, true_jump)[0, 1]) if jump.std() > 0 else float("nan"),
                      jump_ratio=float(np.median(jump) / np.median(true_jump)))
    out["true_jump_median"] = float(np.median(true_jump))
    out["true_jump_p5_p95"] = [float(np.percentile(true_jump, 5)), float(np.percentile(true_jump, 95))]
    return out, est


def real_data_metrics(dff, regs, zpos, levels):
    """real_zcorr_benchmark.evaluate on the synthetic data (same metrics as the report)."""
    import real_zcorr_benchmark as rb

    n_trials = len(levels)
    baseline = np.tile(np.arange(NF) < STIM, n_trials)
    d = dict(dff=dff, regs=regs, zpos=zpos.astype(float), vec_trial=levels, nf=NF, fr=FR,
             baseline=baseline)
    variants = [("none", None), ("zpos", "poly2")] + [(k, "ols") for k in regs]
    res, _, meta = rb.evaluate(d, variants, stim=N_LEVEL)
    return res, meta


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def run(args):
    from modules import compute_zcorr as cz
    from tests.benchmarks.bruker_io import load_bruker_zstack
    from tests.benchmarks.synthetic_zstack import save_zstack_tiff

    t0 = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work or out) / f"work_{out.name}"
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    ds = args.downsample

    # truth volume (lightly denoised z-stack) and the stack given to the correction
    Z, _ = load_bruker_zstack(args.zstack, channel=2, downsample=ds)
    Z = Z.astype(np.float32)
    V = gaussian_filter(Z, (0.5, 1.0 / ds, 1.0 / ds)).astype(np.float32)
    nz, H, W = V.shape
    nm = dict(DEFAULT_NOISE)
    if args.noise_model:
        nm.update({k: v for k, v in json.loads(Path(args.noise_model).read_text()).items()
                   if k in DEFAULT_NOISE})
    print(f"noise model: {nm}", flush=True)
    # the movie is dimmer than the z-stack (movie = scale * stack + offset); the correction keeps
    # the z-stack at its own brightness, with the noise of a 4-raster average (assumes the
    # difference is detector gain, so noise scales with it)
    Vm = (nm["movie_scale"] * V + nm["movie_offset"]).astype(np.float32)
    sd_c = np.sqrt(nm["gain"] / ds**2 / 4 * np.clip(Vm - nm["offset"], 1, None)) / nm["movie_scale"]
    Vc = V + correlated_noise(rng, V.shape, nm["corr_x"], nm["corr_y"]) * sd_c
    Vc = np.clip(Vc, 0, 2**16 - 1)
    zstack_file = work / "zstack_shifted.tif"
    save_zstack_tiff(Vc, zstack_file)  # pre-flipped, as the pipeline's shifted stack
    Zplanes = cz.load_zplanes(str(zstack_file))  # what the pipeline reads back (uint16 cast)

    maps = dict(np.load(args.maps))
    n_trials = args.n_trials
    levels = stim_sequence(n_trials, rng)
    z0 = float(maps.get("z_mean", 17.0)) if args.z0 is None else args.z0
    motion = make_motion(maps, H, W, n_trials, levels, args.scenario, args.amp_scale, z0, rng,
                         args.trial_map_sd, args.nr_sd)
    focal = motion["z0"] + motion["off"]
    cells, rois, footprints = make_cells(V, focal, args.n_cells, ds, rng)
    act_dff, cls = make_activity(len(cells), n_trials, levels, rng)
    print(f"{len(cells)} cells ({(cls == 1).sum()} excited, {(cls == -1).sum()} suppressed), "
          f"ROI size median {np.median([len(p[0]) for p in rois]):.0f} px, {H}x{W}, {nz} planes, "
          f"{n_trials} trials", flush=True)

    # production patch geometry (60 px patches, stride 36, at 1.45 um/px)
    patch = round(60 / ds)
    stride = round(36 / ds)
    lims = cz.patch_grid(H, W, [patch, patch], [stride, stride])

    static = None
    if args.static_residual:
        static = np.load(args.static_residual)["residual"].astype(np.float32)
        if ds > 1:
            from skimage.transform import downscale_local_mean

            static = downscale_local_mean(static, (ds, ds))[:H, :W].astype(np.float32)
        assert static.shape == (H, W), (static.shape, (H, W))
        print(f"static residual added to every frame: SD {static.std():.1f}", flush=True)

    mmap = work / f"Yr_d1_{H}_d2_{W}_d3_1_order_F_frames_{n_trials * NF}_.mmap"
    movie, tr, zt_patch = render(Vm, Zplanes, motion, cells, footprints, act_dff, rois, lims, ds,
                                 rng, mmap, nm, static=static)
    del Vm
    print(f"render done {time.time() - t0:.0f} s", flush=True)

    # pipeline: global z-position (compute_zcorrel, default settings), patch depth profiles
    zc = cz.compute_zcorrel(zstack_file, mmap, export_path=work)
    zpos = np.asarray(zc["zpos"]).astype(int)
    mmap.unlink()
    r = cz.patch_depth_profiles(movie, Zplanes, lims)
    del movie
    print(f"zpos + profiles done {time.time() - t0:.0f} s", flush=True)

    depth, est = depth_metrics(r, zpos, zt_patch, nz)
    mstats = motion_stats(est["soft"], zpos)
    real_stats = json.loads(str(maps["stats"])) if "stats" in maps else {}
    print("motion stats (estimated soft depth): synthetic | real")
    for k, v in mstats.items():
        print(f"  {k:36s} {np.round(v, 2)} | {np.round(real_stats.get(k, np.nan), 2)}")

    # per-ROI F_anat traces from the pipeline functions
    roi_pix = [(p[0], p[1]) for p in rois]
    weights = cz.roi_patch_weights(lims, Zplanes, roi_pix)
    n_roi = len(rois)

    # As in production: the argmax F_anat movie is built from float32 profiles, while soft and
    # auto read patch_depth_profiles.npz, saved as float16 (auto also takes its argmax from it).
    r16 = r.astype(np.float16).astype(np.float32)

    def traces(mode, beta=200.0, prof=r16):
        half = 5 if mode == "argmax" else 8
        return cz.roi_f_anat_traces(prof, zpos, weights, n_roi, mode, beta, half, 1.0)

    fz = {"argmax": traces("argmax", prof=r), "argmax_f16": traces("argmax")}
    for beta in (400, 200, 100):
        fz[f"soft{beta}"] = traces("soft", beta)
    fz["soft200_f32"] = traces("soft", 200.0, prof=r)
    # one depth: the z-stack plane at the global z-position for every patch
    roi_idx, patch_idx, w = weights
    one = np.zeros((n_roi, len(zpos)))
    np.add.at(one, roi_idx, w[:, zpos].astype(np.float64))
    fz["one_depth"] = one
    fz["oracle"] = tr["F_oracle"]
    F = tr["F"]
    auto_cands = {"argmax": fz["argmax_f16"], **{k: fz[k] for k in ("soft400", "soft200", "soft100")}}
    best, selection = cz.choose_depth_mode_auto(F, auto_cands, zpos)
    fz["auto"] = auto_cands[best]
    print(f"auto selected {best}: {selection}", flush=True)

    F0 = F.mean(1, keepdims=True)
    dff = F / F0 - 1
    truth = (tr["F_act"] - tr["F_act"].mean(1, keepdims=True)) / F0
    noise_dff = (tr["F_noise"] - tr["F_noise"].mean(1, keepdims=True)) / F0

    corrected, dffz = {"none": dff}, {}
    corrected["rigid_zpos"] = rigid_zpos(dff, zpos)
    for name, src, sm in [("one_depth", "one_depth", 1), ("matlab_ref", "argmax", 3),
                          ("argmax", "argmax", 1), ("soft", "soft200", 1),
                          ("soft_float32", "soft200_f32", 1), ("auto", "auto", 1),
                          ("oracle", "oracle", 1), ("_argmax_f16", "argmax_f16", 1)]:
        corrected[name], dffz[name], _ = correct(dff, fz[src], sm)
    none_art = dff - truth - noise_dff

    if args.check_pipeline:
        check_against_pipeline(work, F, rois, zpos, r, lims, zstack_file,
                               {"argmax": corrected["_argmax_f16"], "soft": corrected["soft"],
                                "none": corrected["none"]}, H, W)
    corrected.pop("_argmax_f16")

    results = {}
    per_roi = {}
    for name, c in corrected.items():
        g = ground_truth_metrics(c, truth, noise_dff, none_art, cls, levels)
        per_roi[name] = g.pop("per_roi")
        det = detection_metrics(c, cls, levels)
        per_roi[name]["calls"] = det.pop("calls")
        results[name] = {**g, **det}
    truth_det = detection_metrics(truth + noise_dff, cls, levels)
    truth_det.pop("calls")
    results["truth_with_noise"] = truth_det

    regs = {k: dffz[k] for k in ("one_depth", "argmax", "soft", "auto", "oracle")}
    regs["uni_mm3"] = dffz["matlab_ref"]
    try:
        real, meta = real_data_metrics(dff, regs, zpos, levels)
    except Exception as e:  # keep the ground-truth results if the real-data metrics fail
        real, meta = {"error": repr(e)}, {}

    summary = dict(
        args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
        n_roi=n_roi, n_excited=int((cls == 1).sum()), n_suppressed=int((cls == -1).sum()),
        shape=[nz, H, W], n_frames=int(len(zpos)), patch=patch, stride=stride,
        auto_selected=best, auto_report=selection, depth=depth, motion_stats=mstats,
        real_motion_stats=real_stats, methods=results,
        real_data_metrics=real, real_data_meta=meta, seconds=round(time.time() - t0),
        zpos_range=[int(zpos.min()), int(zpos.max())],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json))
    np.savez_compressed(
        out / "traces.npz", levels=levels, cls=cls, zpos=zpos, cells=cells,
        truth=truth.astype(np.float32), noise_dff=noise_dff.astype(np.float32),
        depth_soft=est["soft"].astype(np.float16), depth_argmax=est["argmax"].astype(np.float16),
        depth_true=zt_patch.astype(np.float16), zcorr=np.asarray(zc["zcorr"], np.float16),
        **{f"corr_{k}": v.astype(np.float32) for k, v in corrected.items()},
        **{f"roi_{m}_{k}": np.asarray(v) for m, d in per_roi.items() for k, v in d.items()},
    )
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    print_table(summary)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


def check_against_pipeline(work, F, rois, zpos, r, lims, zstack_file, corrected, H, W):
    """Run motion_correction.run_roi_zcorr on a fake export and compare with this script."""
    from modules import compute_zcorr as cz
    from modules import motion_correction as mc

    exp = work / "export"
    plane = exp / "suite2p" / "plane0"
    plane.mkdir(parents=True, exist_ok=True)
    np.save(plane / "F.npy", F.astype(np.float32))
    stat = np.array([{"ypix": yy, "xpix": xx, "npix": len(yy)} for yy, xx in rois], dtype=object)
    np.save(plane / "stat.npy", stat, allow_pickle=True)
    np.savez(exp / "z_correlation.npz", zpos=zpos.astype(np.uint16))
    cz.save_patch_depth_profiles(exp / "patch_depth_profiles.npz", r, lims, zpos, zstack_file)
    for mode, mine in [("argmax", "argmax"), ("soft", "soft")]:
        params = {"params_mcorr": {"z_motion_correction": {"roi_correction": {
            "depth_mode": mode, "beta": 200, "half_window": 8}}}}
        mc.run_roi_zcorr(exp, params)
        got = np.load(exp / "F_roi_zcorrected.npz")["dff_corrected"]
        # the pipeline stores the profiles as float16, so allow small differences
        diff = np.abs(got - corrected[mine]).max()
        scale = np.abs(corrected["none"] - corrected[mine]).max()
        print(f"pipeline check {mode}: max |difference| {diff:.2e} "
              f"(size of the correction {scale:.2e})", flush=True)
        if diff > 1e-3 * scale:
            raise RuntimeError(f"run_roi_zcorr ({mode}) differs from this script by {diff}")


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def print_table(s):
    print(f"\ndepth (planes): true jump median {s['depth']['true_jump_median']:.2f}")
    for k in ("global", "argmax", "soft"):
        d = s["depth"][k]
        print(f"  {k:8s} rmse {d['rmse']:.2f}  jump ratio {d['jump_ratio']:.2f}  jump map r {d['jump_map_r']:.2f}")
    print(f"\n{'method':12s} {'art.left':>9s} {'95% CI':>15s} {'all':>6s} {'resp':>6s} {'FP exc/sup':>11s} {'TP':>5s} {'r':>5s}")
    for k, m in s["methods"].items():
        if k == "truth_with_noise":
            print(f"{'truth+noise':12s} {'':>9s} {'':>15s} {'':>6s} {'':>6s} "
                  f"{m['fp_excited']:>5d}/{m['fp_suppressed']:<5d} {m['tp_excited']:5.2f}")
            continue
        ci = m["artifact_left_ci"]
        print(f"{k:12s} {m['artifact_left']:9.3f} [{ci[0]:.3f},{ci[1]:.3f}] {m['artifact_left_all']:6.3f} "
              f"{m['response_ratio_median']:6.2f} {m['fp_excited']:>5d}/{m['fp_suppressed']:<5d} "
              f"{m['tp_excited']:5.2f} {m['trace_r_median']:5.2f}")
    real = s["real_data_metrics"]
    if "error" not in real:
        print("\nreal-data metrics on the synthetic data:")
        for k, m in real.items():
            print(f"  {k:18s} trial_zdep {m['trial_zdep']:+.2f}  zlock {m['zlock_corr']:+.2f}  "
                  f"inject_coupled {m['inject_coupled']:.2f}")


def _noise(dff):
    """Median over ROIs of the frame-to-frame noise SD in ΔF/F."""
    n = np.median(np.abs(np.diff(dff, axis=1)), 1) / 0.6745 / np.sqrt(2)
    return float(np.median(n[n > 0]))


def artifact_size(dff, removed, levels=None):
    """Per ROI: z-component removed by the correction at the stimulus-locked jump (trial average
    over all trials, frames 27-31 minus 10-19), in units of the ROI's frame-to-frame noise."""
    noise = np.median(np.abs(np.diff(dff, axis=1)), 1) / 0.6745 / np.sqrt(2)
    avg = trial_avg(removed)
    size = avg[:, 27:32].mean(1) - avg[:, 10:STIM].mean(1)
    return size[noise > 0] / noise[noise > 0]  # ROIs with constant traces are left out


def compare_real(real_export, synthetic_dirs, out, real_f=None):
    """Size of the z-artifact per ROI, real recording vs synthetic recordings (same measure).
    real_f: real ROI traces to use instead of Suite2p's F.npy (iscell ROIs only), e.g. plain ROI
    averages of the registered movie, which match how the synthetic ROI traces are made."""
    plane = real_export / "suite2p" / "plane0"
    iscell = np.load(plane / "iscell.npy")[:, 0] > 0
    F = (np.load(real_f) if real_f else np.load(plane / "F.npy")[iscell]).astype(np.float64)
    Fz = np.load(real_export / "fanat_variants" / "f_cell_anat_rules.npz")["prod"]
    dff = run_dff(F)
    c, _, _ = correct(dff, Fz, 1)
    noise = {"real": _noise(dff)}
    sizes = {"real": artifact_size(dff, dff - c)}
    names = [d.name for d in synthetic_dirs]
    for d in synthetic_dirs:
        t = np.load(d / "traces.npz")
        key = d.name if names.count(d.name) == 1 else f"{d.parent.name}/{d.name}"
        sizes[key] = artifact_size(t["corr_none"], t["corr_none"] - t["corr_argmax"])
        noise[key] = _noise(t["corr_none"])
    res = {}
    for k, v in sizes.items():
        a = np.abs(v)
        res[k] = dict(n_roi=int(len(v)), noise_dff_median=noise[k], median=float(np.median(a)), p75=float(np.percentile(a, 75)),
                      p90=float(np.percentile(a, 90)), frac_above_1=float((a > 1).mean()),
                      frac_negative=float((v < 0).mean()))
        print(f"{k:22s} n {len(v):4d}  noise {noise[k]:.3f}  |size| median {res[k]['median']:.2f}  p75 {res[k]['p75']:.2f}  "
              f"p90 {res[k]['p90']:.2f}  >1 noise sd {res[k]['frac_above_1']:.2f}  "
              f"negative {res[k]['frac_negative']:.2f}")
    Path(out).write_text(json.dumps(res, indent=1))
    np.savez(Path(out).with_suffix(".npz"), **sizes)

def align_stack_to_meanimg(export, zstack, maps_file, b=40):
    """Suite2p mean image of a real recording against the z-stack at the focal depth of the
    motion maps: orientation (as is / flipped), shift, and the brightness relation
    mean image = scale * z-stack + offset (fit on lightly smoothed images, border b px excluded)."""
    from scipy.ndimage import shift as nd_shift
    from skimage.registration import phase_cross_correlation

    from tests.benchmarks.bruker_io import load_bruker_zstack

    ops = np.load(export / "suite2p" / "plane0" / "ops.npy", allow_pickle=True).item()
    M = ops["meanImg"].astype(np.float32)
    Z, _ = load_bruker_zstack(zstack, channel=2, downsample=1)
    V = gaussian_filter(Z.astype(np.float32), (0.5, 1.0, 1.0))
    maps = dict(np.load(maps_file))
    focal = float(maps["z_mean"]) + patch_map_to_pixels(maps["offset"], maps["centers"],
                                                        maps["shape"], V.shape[1:])
    img = sample_volume(V, np.clip(focal, 0, V.shape[0] - 1.001))
    best = None
    for name, cand in (("as is", img), ("flipped", img[::-1])):
        sh = phase_cross_correlation(M, cand, upsample_factor=4)[0]
        c = nd_shift(cand, sh, order=1)[b:-b, b:-b]
        r = np.corrcoef(gaussian_filter(M, 1)[b:-b, b:-b].ravel(), gaussian_filter(c, 1).ravel())[0, 1]
        if best is None or r > best[0]:
            best = (r, name, c, sh)
    r_img, orient, c, sh = best
    scale, offset = np.polyfit(gaussian_filter(c, 1).ravel(), gaussian_filter(M, 1)[b:-b, b:-b].ravel(), 1)
    return dict(M=M, img=img, ops=ops, r=float(r_img), orient=orient, shift=sh, scale=float(scale),
                offset=float(offset), border=b)


def measure_static_residual(export, zstack, maps_file, out):
    """The part of the real mean image that the z-stack does not explain, in z-stack coordinates,
    for `run --static-residual`: residual = mean image - (scale * z-stack + offset).

    The real movie contains structure that is not in the z-stack (r = 0.945 between the two on
    D1M2 run1). Without it the synthetic movie correlates better with the z-stack and its
    correlation profile over depth is sharper than in the real recording, which changes how the
    global z-position follows fast jumps. Added to every synthetic frame, it is fixed in time."""
    from scipy.ndimage import shift as nd_shift

    a = align_stack_to_meanimg(export, zstack, maps_file)
    b = a["border"]
    ones = np.ones_like(a["M"])
    Mc = nd_shift(a["M"], -a["shift"], order=1)  # mean image moved onto the (oriented) stack
    valid = nd_shift(ones, -a["shift"], order=0) > 0.5
    if a["orient"] == "flipped":
        Mc, valid = Mc[::-1], valid[::-1]
    res = Mc - (a["scale"] * a["img"] + a["offset"])
    valid[:b], valid[-b:], valid[:, :b], valid[:, -b:] = False, False, False, False
    res = np.where(valid, res, 0).astype(np.float32)
    pred = a["scale"] * a["img"][valid]
    info = dict(residual_sd=float(res[valid].std()), stack_part_sd=float(pred.std()),
                residual_var_fraction=float(res[valid].var() / (res[valid].var() + pred.var())),
                r_meanimg_vs_zstack=a["r"], orientation=a["orient"], shift=[float(x) for x in a["shift"]],
                scale=a["scale"], offset=a["offset"], border=b)
    np.savez_compressed(out, residual=res, valid=valid, info=json.dumps(info))
    print(json.dumps(info, indent=1))


def measure_noise_model(export, zstack, maps_file, out, t0=3000, n=600):
    """Brightness and noise of a real registered movie, for `run --noise-model`:
    movie = movie_scale * z-stack + movie_offset (z-stack at the focal depth of the motion maps,
    fit on the Suite2p mean image); per-pixel frame-to-frame variance = gain * (mean - offset);
    neighbour correlations of that noise along (corr_x) and between (corr_y) lines."""
    a = align_stack_to_meanimg(export, zstack, maps_file)
    plane = export / "suite2p" / "plane0"
    Ly, Lx = a["ops"]["Ly"], a["ops"]["Lx"]
    scale, offset_m, r_img, orient = a["scale"], a["offset"], a["r"], a["orient"]
    mov = np.memmap(plane / "data.bin", dtype=np.int16, mode="r").reshape(-1, Ly, Lx)
    Y = np.asarray(mov[t0 : t0 + n]).astype(np.float32)
    D = np.diff(Y, axis=0) / np.sqrt(2)
    mean = Y.mean(0)
    ok = (mean > 40) & (mean < 1500)
    g, o = np.polyfit(mean[ok], D.var(0)[ok], 1)

    def cc(a, b2):
        a = a - a.mean(0)
        b2 = b2 - b2.mean(0)
        return float((a * b2).mean() / np.sqrt((a * a).mean() * (b2 * b2).mean()))

    c2 = D[:, 100:-100, 100:-100]
    res = dict(movie_scale=float(scale), movie_offset=float(offset_m), gain=float(g),
               offset=float(-o / g), corr_x=cc(c2[:, :, :-1], c2[:, :, 1:]),
               corr_y=cc(c2[:, :-1], c2[:, 1:]), zstack_vs_meanimg_r=float(r_img),
               zstack_orientation=orient, frames=[t0, t0 + n])
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


REAL_KEY = {"none": "none", "rigid_zpos": "zpos:poly2", "one_depth": "one_depth:ols",
            "matlab_ref": "uni_mm3:ols", "argmax": "argmax:ols", "soft": "soft:ols",
            "auto": "auto:ols", "oracle": "oracle:ols"}
GT_METRICS = ("artifact_left", "artifact_left_all", "response_ratio_median", "response_abs_err_rel",
              "trace_r_median", "fp_rate", "tp_excited", "tp_suppressed")
REAL_METRICS = ("trial_zdep", "zlock_corr", "inject_coupled")


def _group(s):
    a = s["args"]
    return "rigid" if a["scenario"] == "rigid" else f"amp{a['amp_scale']:g}"


def _stats(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                min=float(v.min()), max=float(v.max()))


def aggregate(run_dirs, out):
    """Pool synthetic recordings by scenario (realistic at each amplitude, rigid): per method,
    mean / SD / range over recordings (seeds) of every metric, and per-recording paired
    differences between methods. Writes <out>.json and a long-format <out>.csv."""
    rows, groups = [], {}
    for d in run_dirs:
        s = json.loads((d / "summary.json").read_text())
        g = _group(s)
        groups.setdefault(g, []).append((d.name, s))
        seed = s["args"]["seed"]
        for k, m in s["methods"].items():
            if k == "truth_with_noise":
                continue
            for met in GT_METRICS:
                rows.append((g, seed, d.name, k, met, m[met]))
            real = s["real_data_metrics"].get(REAL_KEY.get(k, ""), {})
            for met in REAL_METRICS:
                if met in real:
                    rows.append((g, seed, d.name, k, "real_" + met, real[met]))
        for k in ("global", "argmax", "soft"):
            for met in ("rmse", "jump_ratio", "jump_map_r"):
                rows.append((g, seed, d.name, "depth_" + k, met, s["depth"][k][met]))
        for met, v in s["motion_stats"].items():
            if np.isscalar(v):
                rows.append((g, seed, d.name, "motion", met, v))
        rows.append((g, seed, d.name, "auto", "selected_" + s["auto_selected"], 1.0))
    res = {}
    for g, runs in groups.items():
        sel = lambda r: [x for x in rows if x[0] == g and r(x)]  # noqa: E731
        tab = {}
        for (_, _, _, k, met, _) in sel(lambda x: True):
            tab.setdefault(k, {}).setdefault(met, None)
        for k in tab:
            for met in tab[k]:
                tab[k][met] = _stats([x[5] for x in sel(lambda x: x[3] == k and x[4] == met)])
        # paired, per recording: how often method A leaves less artifact than method B
        art = {k: {x[2]: x[5] for x in sel(lambda x: x[3] == k and x[4] == "artifact_left")}
               for k in tab if "artifact_left" in tab[k]}
        pairs = {}
        for a, b in (("soft", "argmax"), ("soft", "matlab_ref"), ("auto", "argmax"),
                     ("argmax", "matlab_ref"), ("soft", "rigid_zpos"), ("soft", "oracle")):
            dif = [art[a][n] - art[b][n] for n in art[a]]
            pairs[f"{a}-{b}"] = dict(_stats(dif), n_a_better=int(sum(x < 0 for x in dif)))
        res[g] = dict(runs=[n for n, _ in runs], methods=tab, paired_artifact_left=pairs,
                      real_motion_stats=runs[0][1]["real_motion_stats"])
    out = Path(out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=_json))
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("group,seed,run,method,metric,value\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    order = ["none", "rigid_zpos", "one_depth", "matlab_ref", "argmax", "soft", "soft_float32",
             "auto", "oracle"]
    for g in sorted(res):
        t = res[g]["methods"]
        print(f"\n== {g}  ({len(res[g]['runs'])} recordings)")
        print(f"{'method':12s} {'art.left':>17s} {'resp':>6s} {'FP rate':>8s} {'TP exc':>7s} "
              f"{'trial_zdep':>10s} {'zlock':>6s}")
        for k in order:
            m = t[k]
            al = m["artifact_left"]
            rz = m.get("real_trial_zdep", {}).get("mean", np.nan)
            zl = m.get("real_zlock_corr", {}).get("mean", np.nan)
            print(f"{k:12s} {al['mean']:6.3f} [{al['min']:.3f},{al['max']:.3f}] "
                  f"{m['response_ratio_median']['mean']:6.2f} {m['fp_rate']['mean']:8.3f} "
                  f"{m['tp_excited']['mean']:7.2f} {rz:10.2f} {zl:6.2f}")
        for k, v in res[g]["paired_artifact_left"].items():
            print(f"  {k:20s} diff {v['mean']:+.3f} [{v['min']:+.3f},{v['max']:+.3f}]  "
                  f"first better in {v['n_a_better']}/{v['n']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    nmp = sub.add_parser("noise-model")
    nmp.add_argument("real_export", type=Path)
    nmp.add_argument("--zstack", type=Path, required=True)
    nmp.add_argument("--maps", type=Path, required=True)
    nmp.add_argument("--out", type=Path, required=True)
    sr = sub.add_parser("static-residual")
    sr.add_argument("real_export", type=Path)
    sr.add_argument("--zstack", type=Path, required=True)
    sr.add_argument("--maps", type=Path, required=True)
    sr.add_argument("--out", type=Path, required=True, help="output .npz")
    a = sub.add_parser("aggregate")
    a.add_argument("runs", type=Path, nargs="+", help="run folders (each with summary.json)")
    a.add_argument("--out", type=Path, required=True, help="output stem (.json and .csv written)")
    c = sub.add_parser("compare-real")
    c.add_argument("real_export", type=Path)
    c.add_argument("synthetic", type=Path, nargs="+")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--real-f", type=Path, default=None,
                   help="real ROI traces (.npy, iscell ROIs) to use instead of Suite2p F.npy")
    m = sub.add_parser("maps")
    m.add_argument("profiles", type=Path)
    m.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--zstack", type=Path, required=True)
    r.add_argument("--maps", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, default=None, help="folder for the temporary movie memmap")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--scenario", choices=["realistic", "rigid"], default="realistic")
    r.add_argument("--amp-scale", type=float, default=1.0)
    r.add_argument("--downsample", type=int, default=1)
    r.add_argument("--n-trials", type=int, default=100)
    r.add_argument("--n-cells", type=int, default=700)
    r.add_argument("--z0", type=float, default=None)
    r.add_argument("--trial-map-sd", type=float, default=0.5,
                   help="SD of the per-trial change of the jump's spatial pattern (fraction)")
    r.add_argument("--nr-sd", type=float, default=1.0, help="per-frame non-rigid depth noise (planes)")
    r.add_argument("--noise-model", type=Path, default=None,
                   help="JSON from `noise-model` (default: the first runs' model)")
    r.add_argument("--static-residual", type=Path, default=None,
                   help="npz from static-residual: real mean-image structure not in the z-stack, "
                        "added to every frame")
    r.add_argument("--check-pipeline", action="store_true")
    r.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()
    if args.cmd == "maps":
        derive_maps(args.profiles, args.out)
    elif args.cmd == "noise-model":
        measure_noise_model(args.real_export, args.zstack, args.maps, args.out)
    elif args.cmd == "static-residual":
        measure_static_residual(args.real_export, args.zstack, args.maps, args.out)
    elif args.cmd == "aggregate":
        aggregate(args.runs, args.out)
    elif args.cmd == "compare-real":
        compare_real(args.real_export, args.synthetic, args.out, args.real_f)
    else:
        run(args)


if __name__ == "__main__":
    main()
