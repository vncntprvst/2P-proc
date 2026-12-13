"""Held-out trial z-dependence with a reference whose depth-estimate noise is independent.

The usual reference (``uni_mm3``, F_anat from the per-patch argmax depth) and the F_anat-based
corrections are built from the same depth estimate, so its frame-to-frame noise is shared:
a correction that subtracts that noise scores below 0. Here the per-patch depth profiles are
computed twice, from two disjoint halves of each patch's pixels (alternating bands of lines;
noise is correlated along a line much more than between lines). The correction is built from
one half and scored against the reference built from the other half, then the other way round.

Each half uses half the pixels, so its depth estimate is noisier than the full one: the
scores are for a slightly worse correction than the pipeline's.

Writes <export>/fanat_variants/fanat_profiles_split.npz (half profiles) and
<export>/benchmark/real_zcorr_benchmark_split.json.

Usage
-----
    python validation/split_half_reference.py <export_dir> --params params.json [--stim 1]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fanat_variants import (  # noqa: E402
    f_cell_from_weights,
    f_cell_from_z,
    load_zstack,
    select_production,
    soft_rule,
)
from real_zcorr_benchmark import DEFAULT_PARAMS, evaluate, load_inputs  # noqa: E402


def half_mask(Ny, Nx, band):
    """True on lines of half A: alternating bands of ``band`` lines."""
    return np.repeat(((np.arange(Ny) // band) % 2 == 0)[:, None], Nx, 1)


def pearson_profiles_masked(mov, Z, lims, mask, chunk=1000):
    """As fanat_variants.pearson_profiles, using only the pixels of each patch where ``mask``."""
    T = mov.shape[0]
    r = np.zeros((T, len(lims), Z.shape[0]), np.float32)
    for k, (y0, y1, x0, x1) in enumerate(lims):
        m = mask[y0:y1, x0:x1].ravel()
        zp = Z[:, y0:y1, x0:x1].reshape(Z.shape[0], -1)[:, m].astype(np.float64)
        zp -= zp.mean(1, keepdims=True)
        zp /= np.linalg.norm(zp, axis=1, keepdims=True) + 1e-12
        for s in range(0, T, chunk):
            fp = mov[s : s + chunk, y0:y1, x0:x1].reshape(min(chunk, T - s), -1)[:, m].astype(np.float64)
            fp -= fp.mean(1, keepdims=True)
            fp /= np.linalg.norm(fp, axis=1, keepdims=True) + 1e-12
            r[s : s + chunk, k] = fp @ zp.T
    return r


def load_movie(export):
    from caiman.mmapping import load_memmap

    mmap = sorted(export.glob("*/*_order_F_frames_*.mmap"))  # motion-corrected movie (not CNMF's)
    if len(mmap) != 1:
        raise FileNotFoundError(f"expected one motion-corrected mmap in {export}, found {mmap}")
    Yr, dims, T = load_memmap(str(mmap[0]))
    Ny, Nx = dims
    return np.clip(np.reshape(Yr.T, [T, Ny, Nx], order="F"), 0, 2**16 - 1).astype(np.float32)


def split_profiles(export, band, zstack=None, check_frames=200):
    out = export / "fanat_variants" / "fanat_profiles_split.npz"
    if out.exists():
        d = np.load(out)
        if int(d["band"]) == band:
            return d["rA"].astype(np.float32), d["rB"].astype(np.float32)
    prof = np.load(export / "fanat_variants" / "fanat_profiles.npz")
    lims = prof["lims"]
    if zstack is None:
        if not (export / "patch_depth_profiles.npz").exists():
            raise FileNotFoundError(f"no patch_depth_profiles.npz in {export}: pass --zstack")
        zstack = str(np.load(export / "patch_depth_profiles.npz")["zstack_path"])
    mov = load_movie(export)
    Z = load_zstack(zstack)
    Ny, Nx = mov.shape[1:]
    # check: all pixels reproduce the stored profiles
    full = pearson_profiles_masked(mov[:check_frames], Z, lims, np.ones((Ny, Nx), bool))
    err = np.abs(full - prof["r"][:check_frames]).max()
    if err > 1e-3:
        raise RuntimeError(f"recomputed profiles differ from fanat_profiles.npz (max {err:.2g})")
    mask = half_mask(Ny, Nx, band)
    rA = pearson_profiles_masked(mov, Z, lims, mask)
    rB = pearson_profiles_masked(mov, Z, lims, ~mask)
    np.savez_compressed(out, rA=rA.astype(np.float16), rB=rB.astype(np.float16), band=band)
    return rA, rB


def f_cell_variants(r, prof):
    zpos, roi_idx, patch_idx, w = (prof[k] for k in ["zpos", "roi_idx", "patch_idx", "w"])
    n_roi = int(prof["n_roi"])
    out = {"argmax": f_cell_from_z(select_production(r, zpos).astype(int), roi_idx, patch_idx, w, n_roi)}
    for beta in (100, 200):
        out[f"soft{beta}"] = f_cell_from_weights(soft_rule(r, zpos, beta, 8, 1), roi_idx, patch_idx, w, n_roi)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--stim", type=int, default=4)
    ap.add_argument("--band", type=int, default=4, help="lines per band of the pixel split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zstack", type=Path, default=None,
                    help="shifted z-stack (zstack_shifted.tif); default: from patch_depth_profiles.npz")
    args = ap.parse_args()
    exp = args.export_dir
    p = dict(DEFAULT_PARAMS)
    p.update(json.loads(args.params.read_text()))

    prof = np.load(exp / "fanat_variants" / "fanat_profiles.npz")
    rA, rB = split_profiles(exp, args.band, args.zstack)
    fz = {}
    for h, r in (("full", prof["r"]), ("A", rA), ("B", rB)):
        for k, v in f_cell_variants(r, prof).items():
            fz[f"{h}{k}"] = v
    d = load_inputs(exp, p, fz)

    fits = [("argmax_mm3", "ols"), ("argmax_raw", "ols"), ("soft100_raw", "ols"), ("soft200_raw", "ols")]
    base = [("none", None), ("zpos", "poly2")]
    res = {}
    # 1) usual set-up, rebuilt here: full-pixel correction, full-pixel argmax reference
    res["ref_full"] = evaluate(d, base + [(f"full{a}", f) for a, f in fits], args.seed, args.stim,
                               ref="fullargmax_mm3")[0]
    # 2) independent: correction from one half, reference from the other half
    for c, rf in (("A", "B"), ("B", "A")):
        res[f"corr{c}_ref{rf}"] = evaluate(
            d, base + [(f"{c}{a}", f) for a, f in fits] + [(f"full{a}", f) for a, f in fits],
            args.seed, args.stim, ref=f"{rf}argmax_mm3")[0]
    # 3) control: correction and reference from the same half (shared noise again)
    res["corrA_refA"] = evaluate(d, base + [(f"A{a}", f) for a, f in fits], args.seed, args.stim,
                                 ref="Aargmax_mm3")[0]
    meta = evaluate(d, [("none", None)], args.seed, args.stim, ref="fullargmax_mm3")[2]
    (exp / "benchmark").mkdir(exist_ok=True)
    (exp / "benchmark" / "real_zcorr_benchmark_split.json").write_text(
        json.dumps(dict(meta=meta, band=args.band, results=res), indent=1))

    def zd(key, name):
        return res[key][name]["trial_zdep"]

    print(f"{'correction':14s}{'same est.':>11s}{'indep. ref':>12s}{'half->half':>12s}{'same half':>11s}")
    for a, f in [("none", None), ("zpos", "poly2")] + fits:
        name = a if f is None else f"{a}:{f}"
        nm = name if a in ("none", "zpos") else None
        same = zd("ref_full", nm or f"full{name}")
        indep_full = np.mean([zd(k, nm or f"full{name}") for k in ("corrA_refB", "corrB_refA")])
        hh = np.mean([zd(f"corr{c}_ref{rf}", nm or f"{c}{name}") for c, rf in (("A", "B"), ("B", "A"))])
        sh = zd("corrA_refA", nm or f"A{name}")
        print(f"{name:14s}{same:11.3f}{indep_full:12.3f}{hh:12.3f}{sh:11.3f}")


if __name__ == "__main__":
    main()
