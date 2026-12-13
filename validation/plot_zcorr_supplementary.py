"""Supplementary methods figure for the non-rigid z-correction.

Compares four settings: no correction, global z fit (quadratic fit of ΔF/F on the global
z-position, the MATLAB 'rigid' option), non-rigid F_anat with the pipeline's automatic depth
rule (depth_mode = "auto"), and, on synthetic data only, the true-depth reference.

  a  synthetic recordings with known ground truth (synthetic_groundtruth_benchmark.py)
     a1  artifact left over time in one recording: RMS over non-responding cells of the
         trial-averaged residual (corrected - true activity - known noise), strongest stimulus
     a2  the metric used on real recordings (held-out trial z-dependence) against the
         ground-truth artifact left, one dot per recording
  b  real recordings (real_zcorr_benchmark.py)
     b1  D1M2 08292026 run1, 67.5 mJ: trial-averaged z-motion (mean per-patch depth), ΔF/F per
         ROI for each method and the artifact predicted by F_anat, and below each heatmap the mean
         ΔF/F of all ROIs and of the quarters predicted to dim or brighten most
     b2  held-out trial z-dependence and injected z-coupled signal kept, per recording

The depth rule that auto selects on each real recording is computed with the pipeline function
(compute_zcorr.choose_depth_mode_auto) and cached in --auto-json.

Usage
-----
    python validation/plot_zcorr_supplementary.py AGGREGATE_CSV EXAMPLE_RUN --auto-json FILE \
        --out figure.png
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from make_realdata_figures import ROWS, SESSIONS  # noqa: E402
from real_zcorr_benchmark import fit_model, load_inputs, stim_jump, trial_avg  # noqa: E402
from stim_response_analysis import DEFAULT_PARAMS  # noqa: E402

NF, STIM, FR, N_LEVEL = 80, 20, 20.0, 5  # synthetic trial layout
METHODS = ["none", "rigid_zpos", "auto", "oracle"]
LABEL = {"none": "no correction", "rigid_zpos": "global z fit", "auto": "non-rigid (auto)",
         "oracle": "true depth (reference)"}
COLOR = {"none": "#999999", "rigid_zpos": "#E69F00", "auto": "#009E73", "oracle": "#000000"}
REAL_ROWS = ["D1M2 laser (S2P)", "B1M0 laser", "B2M0 laser", "A2M0 laser",
             "D1M2 vF", "B1M0 vF", "B2M0 vF"]  # rows of b2; a row may hold several runs (ROWS)
REAL_SESSIONS = [s for row in REAL_ROWS for s in ROWS[row]]
EXAMPLE = "D1M2 laser (S2P)"
REAL_METRICS = [("trial_zdep", "held-out trial z-dependence\n(0 = no z left)", 0.0),
                ("inject_coupled", "injected z-coupled signal kept\n(1 = all kept)", 1.0)]


# ── synthetic ───────────────────────────────────────────────────────────────────


def load_aggregate(csv_path):
    v = defaultdict(dict)  # (group, method, metric) -> {run: value}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            v[(r["group"], r["method"], r["metric"])][r["run"]] = float(r["value"])
    return v


def panel_time(ax, run_dir):
    t = np.load(run_dir / "traces.npz")
    strong = t["levels"] == N_LEVEL
    non = np.flatnonzero(t["cls"] == 0)
    tt = (np.arange(NF) - STIM) / FR
    for k in METHODS:
        res = t["corr_" + k][non] - t["truth"][non] - t["noise_dff"][non]
        a = res.reshape(len(non), -1, NF)[:, strong].mean(1)
        a -= a[:, 10:STIM].mean(1, keepdims=True)
        ax.plot(tt, np.sqrt((a**2).mean(0)), color=COLOR[k], lw=1.3, label=LABEL[k])
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("time from stimulus (s)")
    ax.set_ylabel("artifact left (ΔF/F)\nRMS over non-responding cells")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Artifact over time (one recording, {int(strong.sum())} trials of the "
                 "strongest stimulus)", loc="left", fontsize=8.5)


def panel_metric_vs_truth(ax, v, group, xlabel):
    for k in METHODS:
        gt, rd = v[(group, k, "artifact_left")], v[(group, k, "real_trial_zdep")]
        runs = sorted(set(gt) & set(rd))
        if not runs:
            print(f"warning: no real-data metric for {k} in group {group}")
            continue
        ax.plot([rd[r] for r in runs], [gt[r] for r in runs], "o", ms=4.5, color=COLOR[k],
                mec="white", mew=0.5, label=f"{LABEL[k]} (n={len(runs)})")
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("artifact left (ground truth)\nfraction of uncorrected")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Real-recording metric against ground truth", loc="left", fontsize=8.5)


# ── real ────────────────────────────────────────────────────────────────────────


def compute_auto(out_json):
    """Run the pipeline's auto depth choice on each real recording (as run_roi_zcorr does).

    Recordings already in ``out_json`` are not recomputed.
    """
    from modules import compute_zcorr as cz
    from real_zcorr_benchmark import load_extraction

    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    for label in REAL_SESSIONS:
        if label in res:
            continue
        exp = SESSIONS[label][0]
        F, _, _ = load_extraction(exp)
        zpos = np.load(exp / "z_correlation.npz")["zpos"].astype(float)
        sweep = np.load(exp / "fanat_variants" / "f_cell_anat_soft_sweep.npz")
        cands = {"argmax": np.load(exp / "stim_resp" / "F_cell_anat_variants.npz")["uniform"]}
        cands.update({f"soft{b}": sweep[f"soft_b{b}_w8_g1"] for b in (400, 200, 100)})
        _, res[label] = cz.choose_depth_mode_auto(np.asarray(F, np.float64), cands, zpos)
        print(label, res[label]["selected"])
    out_json.write_text(json.dumps(res, indent=1))
    return res


def auto_variant(selected):
    """Benchmark variant key for the auto choice (soft sweep, ±8 planes, σ = 1)."""
    if selected == "argmax":
        return "", "uni_raw:ols"
    return "soft", f"soft_b{selected[4:]}_w8_g1_raw:ols"


def load_real(auto, split=False):
    """Per b2 row and method, the list of per-run results (one entry for single recordings)."""
    rows = {}
    for row in REAL_ROWS:
        rows[row] = {"none": [], "rigid_zpos": [], "auto": []}
        for label in ROWS[row]:
            bench = SESSIONS[label][0] / "benchmark"
            r = {tag: json.loads((bench / f"real_zcorr_benchmark{'_' + tag if tag else ''}.json")
                                 .read_text())["results"] for tag in ("", "soft")}
            tag, key = auto_variant(auto[label]["selected"])
            for k, v in [("none", r[""]["none"]), ("rigid_zpos", r[""]["zpos:poly2"]), ("auto", r[tag][key])]:
                rows[row][k].append(dict(v))
            if split:  # held-out trial z-dependence against an independent reference
                sp = json.loads((bench / "real_zcorr_benchmark_split.json").read_text())["results"]
                sel = auto[label]["selected"]
                names = {"none": "none", "rigid_zpos": "zpos:poly2", "auto": f"{sel}_raw:ols"}
                for k, n in names.items():
                    rows[row][k][-1]["trial_zdep"] = float(np.mean(
                        [sp[f"corr{c}_ref{rf}"][n if k != "auto" else c + n]["trial_zdep"]
                         for c, rf in (("A", "B"), ("B", "A"))]))
    return rows


def row_mean(runs, metric):
    return float(np.mean([r[metric] for r in runs]))


def delivered_trials(exp, p):
    """Stimulus ID of each trial from what Bruker delivered (rank of the laser pulse width)."""
    f = exp / "stim_sequence.json"
    if not f.exists():
        return None
    widths = [c["outputs"][0]["pulse_width_ms"] for run in json.loads(f.read_text())["runs"]
              for c in run["cycles"]]
    ids = np.searchsorted(np.unique(widths), widths) + 1
    return ids if len(ids) == len(np.tile(p["rand_stim_seq"], p["rand_rep"])) else None


def real_example(label, selected):
    exp, params, stim = SESSIONS[label]
    p = dict(DEFAULT_PARAMS)
    if params and params.exists():
        p.update(json.loads(params.read_text()))
    beta = selected[4:]
    fz = {"auto": np.load(exp / "fanat_variants" / "f_cell_anat_soft_sweep.npz")[f"soft_b{beta}_w8_g1"]}
    d = load_inputs(exp, p, fz)
    dff, nf, vt = d["dff"], d["nf"], d["vec_trial"]
    corr = {"none": dff,
            "rigid_zpos": dff - fit_model("poly2", dff, None, d["zpos"], vt, nf),
            "auto": dff - fit_model("ols", dff, d["regs"]["auto_raw"], d["zpos"], vt, nf)}
    delivered = delivered_trials(exp, p)
    sel = (vt == stim) if delivered is None else (vt == stim) & (delivered == stim)
    d["patch_depth"] = mean_patch_depth(exp, float(beta))
    return d, corr, sel, stim, p


def mean_patch_depth(exp, beta):
    """Mean over patches of the soft per-patch depth (planes = µm), as used by the auto F_anat.

    It reports larger fast jumps than the global z-position (z_correlation.npz); which one is
    closer to the true size is not known (see the real-data report).
    """
    from modules import compute_zcorr as cz

    pr = np.load(exp / "fanat_variants" / "fanat_profiles.npz")
    r, zpos = pr["r"], pr["zpos"].astype(int)
    planes = np.arange(r.shape[2])
    out = np.zeros(len(zpos))
    for a in range(0, len(zpos), 500):
        q = cz.select_patch_depths(r[a:a + 500], zpos[a:a + 500], 8, 1.0, "soft", beta)
        out[a:a + 500] = (q @ planes).mean(1)
    return out


def panel_real_example(sf, d, corr, sel, p):
    nf, fr = d["nf"], d["fr"]
    t = np.arange(1, nf + 1) / fr - p["stim_delay"]
    zg = d["zpos"].reshape(-1, nf)[sel]
    zg = zg - zg[:, : round(fr * p["stim_delay"])].mean(1, keepdims=True)
    zt = d["patch_depth"].reshape(-1, nf)[sel]
    zt = zt - zt[:, : round(fr * p["stim_delay"])].mean(1, keepdims=True)
    pred = trial_avg(d["regs"]["auto_raw"], nf, sel)
    jump = stim_jump(zt.mean(0), round(fr))[0]
    order = np.argsort(pred[:, jump - 1: jump + 3].mean(1))
    vmax = np.quantile(np.abs(trial_avg(d["dff"], nf, sel)), 0.99)
    cols = [("none", LABEL["none"]), ("rigid_zpos", LABEL["rigid_zpos"]), ("auto", LABEL["auto"]),
            ("pred", "artifact predicted\nby F_anat")]
    gs = sf.add_gridspec(3, len(cols), height_ratios=[1, 3.6, 1.3])
    n_q = len(order) // 4  # quartiles of the predicted artifact
    groups = [("predicted to dim (lowest quarter)", order[:n_q], "#2166ac"),
              ("all ROIs", order, "k"), ("predicted to brighten (highest quarter)", order[-n_q:], "#b2182b")]
    tr_axes = []
    for k, (name, title) in enumerate(cols):
        ax = sf.add_subplot(gs[1, k])
        x = pred if name == "pred" else trial_avg(corr[name], nf, sel)
        im = ax.imshow(x[order], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=[t[0] - 0.5 / fr, t[-1] + 0.5 / fr, len(order), 0],
                       interpolation="nearest")
        ax.axvline(0, color="k", ls="--", lw=0.6)
        ax.tick_params(labelbottom=False)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(f"ROIs (n={len(order)})\nsorted by predicted artifact")
        axt = sf.add_subplot(gs[2, k], sharex=ax, sharey=tr_axes[0] if tr_axes else None)
        tr_axes.append(axt)
        for lab, idx, col in groups:
            axt.plot(t, x[idx].mean(0), color=col, lw=1.0 if col != "k" else 1.3, label=lab)
        axt.axvline(0, color="k", ls="--", lw=0.6)
        axt.axhline(0, color="0.8", lw=0.6, zorder=0)
        axt.set_xlabel("time from stimulus (s)")
        if k:
            axt.tick_params(labelleft=False)
        else:
            axt.set_ylabel("mean ΔF/F")
        axz = sf.add_subplot(gs[0, k], sharex=ax)
        if k == 0:
            m, s = zt.mean(0), zt.std(0) / np.sqrt(len(zt))
            axz.fill_between(t, m - s, m + s, color="#b7d3f6", lw=0)
            axz.plot(t, m, color="#0072B2", lw=1.2, label="mean per-patch depth")
            axz.plot(t, zg.mean(0), color="0.4", lw=0.9, ls="--", label="global z-position")
            z_handles = axz.get_legend_handles_labels()
            axz.axvline(0, color="k", ls="--", lw=0.6)
            axz.set_ylabel("Δz (µm)")
            axz.tick_params(labelbottom=False)
        else:
            axz.axis("off")
            if k == 1:
                legend_ax = axz
            if k == 2:
                axz.legend(*z_handles, frameon=False, fontsize=7, loc="center", title="Δz trace (top left)",
                           title_fontsize=7)
        axz.set_title(title, fontsize=8, color=COLOR.get(name, "k") if name != "none" else "k")
    h, lab = tr_axes[0].get_legend_handles_labels()
    legend_ax.legend(h, lab, frameon=False, fontsize=7, loc="center", title="mean ΔF/F traces (bottom row)",
                     title_fontsize=7)
    cb = sf.colorbar(im, ax=sf.axes, fraction=0.03, pad=0.01, shrink=0.6, anchor=(0, 0.6))
    cb.set_label("ΔF/F (trial average)")
    sf.suptitle(f"One recording (D1M2 08292026 run1, 67.5 mJ laser, {int(sel.sum())} trials): "
                "z-motion (mean ± SEM) and trial-averaged ΔF/F", x=0.01, ha="left", fontsize=8.5)


def panel_real_summary(axs, rows, metrics=REAL_METRICS):
    labels = list(rows)
    y = np.arange(len(labels))
    for ax, (met, xlabel, ideal) in zip(axs, metrics):
        for j, k in enumerate(["none", "rigid_zpos", "auto"]):
            ax.plot([row_mean(rows[s][k], met) for s in labels], y + (j - 1) * 0.18, "o", ms=4.5,
                    color=COLOR[k], mec="white", mew=0.5, label=LABEL[k], zorder=3)
            for i, s in enumerate(labels):  # rows with several runs: each run as a small dot
                if len(rows[s][k]) > 1:
                    ax.plot([r[met] for r in rows[s][k]], np.full(len(rows[s][k]), i + (j - 1) * 0.18),
                            "o", ms=2, color=COLOR[k], alpha=0.5, mew=0, zorder=2)
        ax.axvline(ideal, color="0.8", lw=0.8, zorder=0)
        if met == "inject_coupled":
            ax.set_xlim(0.7, 1.05)  # common scale: the differences between methods are small
        ax.set_xlabel(xlabel)
        ax.set_yticks(y, [s.replace(" (S2P)", "") + (f" ({len(rows[s]['none'])} runs)" if len(rows[s]["none"]) > 1 else "")
                          for s in labels])
        ax.invert_yaxis()
    axs[1].tick_params(labelleft=False)
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    axs[0].set_title("Seven recordings, one row each (rows with several runs: mean, and each run as a small dot)",
                     loc="left", fontsize=8.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aggregate_csv", type=Path)
    ap.add_argument("example_run", type=Path)
    ap.add_argument("--auto-json", type=Path, required=True,
                    help="auto depth choice per real recording (computed if missing)")
    ap.add_argument("--group", default="amp1", help="synthetic motion setting for panel a2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", action="store_true",
                    help="B bottom left: held-out trial z-dependence against an independent reference "
                         "(split_half_reference.py): correction and reference from disjoint pixel halves")
    args = ap.parse_args()

    auto = compute_auto(args.auto_json)
    v = load_aggregate(args.aggregate_csv)
    rows = load_real(auto, args.split)
    d, corr, sel, _, p = real_example(EXAMPLE, auto[EXAMPLE]["selected"])

    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(10, 12), layout="constrained")
    sf_a, sf_b = fig.subfigures(2, 1, height_ratios=[1, 2.6])
    sf_b1, sf_b2 = sf_b.subfigures(2, 1, height_ratios=[1.85, 0.75])
    # panel letters: same x and style for A and B, each at the top of its section
    title = dict(x=0.01, ha="left", fontsize=9, fontweight="bold")
    sf_a.suptitle("A   Synthetic recordings with known ground truth (z-stack, depth motion, brightness, "
                  "noise and mean image from D1M2 08292026 run1)", **title)
    sf_b.suptitle("B   Real recordings (no ground truth, so no true-depth reference)", **title)
    ax1, ax2 = sf_a.subplots(1, 2)
    panel_time(ax1, args.example_run)
    a2_label = ("held-out trial z-dependence, reference from the\nsame depth estimate as the correction"
                if args.split else "held-out trial z-dependence\n(metric used on real recordings, B bottom left)")
    panel_metric_vs_truth(ax2, v, args.group, a2_label)
    panel_real_example(sf_b1, d, corr, sel, p)
    axs = sf_b2.subplots(1, 2)
    metrics = REAL_METRICS
    if args.split:
        metrics = [("trial_zdep", "held-out trial z-dependence, independent reference\n"
                    "(correction and reference from separate pixel halves; 0 = no z left)", 0.0)] + REAL_METRICS[1:]
    panel_real_summary(axs, rows, metrics)
    fig.savefig(args.out, dpi=200)
    fig.savefig(args.out.with_suffix(".pdf"))
    print("wrote", args.out)
    for s, r in rows.items():
        picks = sorted({auto[label]["selected"] for label in ROWS[s]})
        print(f"{s:18s} runs={len(r['none'])} auto={','.join(picks):16s} " + "  ".join(
            f"{k}: zdep {row_mean(r[k], 'trial_zdep'):+.2f} kept {row_mean(r[k], 'inject_coupled'):.2f}"
            for k in r))


if __name__ == "__main__":
    main()
