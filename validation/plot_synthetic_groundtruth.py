"""Draft figure for the synthetic ground-truth z-correction benchmark.

Reads the output of `synthetic_groundtruth_benchmark.py aggregate` (the .csv) and the traces of
one synthetic recording, and draws four panels:

  A  artifact left after correction, per method, one small panel per motion setting
     (one dot per recording)
  B  artifact left over time: RMS over non-responders of the trial-averaged residual
     (corrected - true activity - known noise), per method
  C  the real-data metric (trial z-dependence) against the ground-truth artifact left,
     per method and recording: the real-data metric does not separate argmax from soft
  D  false responders (non-responders called significant) and responders found, per method
  and a key at the bottom that defines the motion settings and the methods.

Usage
-----
    python validation/plot_synthetic_groundtruth.py aggregate.csv RUN_DIR --out figure.png
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NF, STIM, FR, N_LEVEL = 80, 20, 20.0, 5
METHODS = ["none", "rigid_zpos", "one_depth", "matlab_ref", "argmax", "soft", "auto", "oracle"]
LABEL = {"none": "none", "rigid_zpos": "global z fit", "one_depth": "one depth",
         "matlab_ref": "MATLAB ref", "argmax": "argmax", "soft": "soft", "auto": "auto",
         "oracle": "true depth"}
# Okabe-Ito colours (colour-blind safe); baselines grey
COLOR = {"none": "#999999", "rigid_zpos": "#E69F00", "one_depth": "#56B4E9",
         "matlab_ref": "#CC79A7", "argmax": "#D55E00", "soft": "#0072B2", "auto": "#009E73",
         "oracle": "#000000"}
# Motion settings of the synthetic recordings. The depth jump at the stimulus is scaled
# (--amp-scale) from the one measured per patch in the real recording (1 plane = 1 µm).
GROUPS = [("amp1", "Motion as measured", "jump ~1 µm, differs across the field"),
          ("amp0.5", "Motion x0.5", "jump ~0.5 µm; ΔF/F artifact as large\nas in the real recording"),
          ("amp2", "Motion x2", "jump ~2 µm (stress test)"),
          ("rigid", "Whole-field motion", "same ~1 µm jump everywhere")]
GNAME = {g: t for g, t, _ in GROUPS}
KEY = (
    "Motion settings (synthetic recordings built from the real z-stack and the per-patch motion "
    "measured in the real recording, D1M2 08292026 run1).\n"
    "  Motion as measured: depth jump at the stimulus as large as measured in the real recording "
    "(about 1 µm, i.e. 1 z-stack plane), and different in different parts of the field.\n"
    "  Motion x0.5: the same jump pattern at half the size. At this size the z-artifact in ΔF/F "
    "is as large as in the real recording (relative to noise); with motion as measured it is "
    "about twice as large.\n"
    "  Motion x2: twice the measured size, to test larger motion.    "
    "Whole-field motion: the whole field moves together by the same amount (field-average jump, "
    "no differences across the field).\n"
    "Correction methods (all fit and subtract a z-dependent component per ROI).\n"
    "  global z fit: quadratic fit of ΔF/F on the global z-position (MATLAB 'rigid' option).    "
    "one depth: F_anat from the single z-stack plane at the global z-position.\n"
    "  MATLAB ref: per-patch best-matching plane (argmax), 3-frame mean.    argmax: same, no "
    "smoothing (pipeline default).    soft: per-patch weighted depth (pipeline option).\n"
    "  auto: pipeline chooses argmax or soft on held-out z-jumps (chose soft every time).    "
    "none: no correction (artifact left = 1 by definition).\n"
    "  true depth: reference, possible only on synthetic data. F_anat from the true per-pixel "
    "depth instead of the estimated one: what this correction achieves with perfect depth "
    "estimation.\n    What it leaves comes from the correction model itself."
)


def load(csv_path):
    v = defaultdict(list)  # (group, method, metric) -> [(run, value)]
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            v[(r["group"], r["method"], r["metric"])].append((r["run"], float(r["value"])))
    return v


def panel_artifact(axs, v):
    meths = METHODS
    for gi, ((g, title, sub), ax) in enumerate(zip(GROUPS, axs)):
        for mi, m in enumerate(meths):
            y = np.array([x for _, x in v[(g, m, "artifact_left")]])
            ax.bar(mi, y.mean(), 0.75, color=COLOR[m], edgecolor="none")
            ax.plot(np.full(len(y), mi), y, "o", ms=2.5, color="0.2", mec="white", mew=0.4)
        n = len(v[(g, "soft", "artifact_left")])
        ax.set_xticks(range(len(meths)), [LABEL[m] for m in meths], rotation=45, ha="right")
        ax.set_title(f"{title} ({n} rec.)\n{sub}", fontsize=7.5)
        if gi == 0:
            ax.set_ylabel("artifact left\n(fraction of uncorrected)")
        else:
            ax.tick_params(labelleft=False)
    axs[0].set_ylim(0, 1.05)


def panel_example(ax, run_dir):
    t = np.load(run_dir / "traces.npz")
    cls, levels = t["cls"], t["levels"]
    strong = levels == N_LEVEL
    non = np.flatnonzero(cls == 0)
    tt = (np.arange(NF) - STIM) / FR
    for k in ("none", "matlab_ref", "argmax", "soft", "oracle"):
        res = t["corr_" + k][non] - t["truth"][non] - t["noise_dff"][non]  # artifact left
        a = res.reshape(len(non), -1, NF)[:, strong].mean(1)
        a -= a[:, 10:STIM].mean(1, keepdims=True)
        ax.plot(tt, np.sqrt((a**2).mean(0)), color=COLOR[k], lw=1.5 if k == "soft" else 1.1,
                label=LABEL[k] if k != "none" else "uncorrected")
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("time from stimulus (s)")
    ax.set_ylabel("artifact left, RMS over\nnon-responding cells (ΔF/F)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"B  Artifact over time ({GNAME['amp0.5']}, strongest stimulus)",
                 loc="left", fontsize=9)


def panel_real_metric(ax, v, group="amp1"):
    for m in ["none", "rigid_zpos", "one_depth", "matlab_ref", "argmax", "soft", "oracle"]:
        gt = dict(v[(group, m, "artifact_left")])
        rd = dict(v[(group, m, "real_trial_zdep")])
        runs = sorted(set(gt) & set(rd))
        ax.plot([rd[r] for r in runs], [gt[r] for r in runs], "o", ms=4, color=COLOR[m],
                label=LABEL[m], mec="white", mew=0.5)
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("trial z-dependence\n(metric used on real recordings, needs no ground truth)")
    ax.set_ylabel("artifact left (ground truth)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    ax.set_title(f"C  Real-recording metric vs ground truth\n({GNAME[group]})", loc="left", fontsize=9)


def panel_detection(axs, v, groups=("amp0.5", "amp1")):
    meths = METHODS
    x = np.arange(len(meths))
    w = 0.8 / len(groups)
    for ax, met, ylab in ((axs[0], "fp_rate", "false responders\n(% of non-responders)"),
                          (axs[1], "tp_excited", "responders found\n(% of excited cells)")):
        for gi, g in enumerate(groups):
            y = [100 * np.mean([z for _, z in v[(g, m, met)]]) for m in meths]
            ax.bar(x + (gi - (len(groups) - 1) / 2) * w, y, w * 0.85,
                   color=[COLOR[m] for m in meths], alpha=1.0 if gi == 0 else 0.4)
        ax.set_ylabel(ylab)
        ax.set_xticks(x, [LABEL[m] for m in meths] if ax is axs[1] else [], rotation=35, ha="right")
    from matplotlib.patches import Patch

    axs[0].legend([Patch(color="0.4"), Patch(color="0.4", alpha=0.4)], [GNAME[g] for g in groups],
                  frameon=False, fontsize=6.5)
    axs[0].set_title("D  Detection at the z-jump", loc="left", fontsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aggregate_csv", type=Path)
    ap.add_argument("example_run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    v = load(args.aggregate_csv)
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11, 10.4), layout="constrained")
    fig.suptitle("Z-correction methods tested on synthetic recordings with known ground truth\n"
                 "(built from the z-stack and the depth motion of D1M2 08292026 run1; "
                 "no panel shows real data)",
                 fontsize=10, fontweight="bold")
    sf_a, sf_bcd, sf_key = fig.subfigures(3, 1, height_ratios=[1, 1.15, 0.38])
    sf_a.suptitle("A  Artifact left after correction (one dot per synthetic recording)",
                  x=0.01, ha="left", fontsize=9)
    axa = sf_a.subplots(1, 4, sharey=True)
    panel_artifact(list(axa), v)
    gs = sf_bcd.add_gridspec(2, 3)
    panel_example(sf_bcd.add_subplot(gs[:, 0]), args.example_run)
    panel_real_metric(sf_bcd.add_subplot(gs[:, 1]), v)
    panel_detection([sf_bcd.add_subplot(gs[0, 2]), sf_bcd.add_subplot(gs[1, 2])], v)
    key = sf_key.add_subplot()
    key.axis("off")
    key.text(0, 1, KEY, va="top", ha="left", fontsize=7, linespacing=1.5)
    fig.savefig(args.out, dpi=200)
    fig.savefig(args.out.with_suffix(".pdf"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
