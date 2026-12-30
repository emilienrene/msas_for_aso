"""Figures 3-7: constrained DAE11 seed matrices, convergence and optimized profiles."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.markers import TICKRIGHT, TICKUP
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.1,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "lines.linewidth": 2.0,
    "savefig.dpi": 220,
})
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from studies.optimization.seed_results import (
    METHODS, OPTIMIZERS, STUDY_CASE, STUDY_DIR, STUDY_GLOB, OUTPUT_DIR, METRIC, Run,
    CONV_XMIN, CONV_XMAX, discover_seeds, collect_runs, build_matrix_summary,
    build_convergence_summary, build_cauchy_summary, load_airfoil, best_airfoil_for_case,
    evaluate_airfoil_cd, airfoil_eval_settings, raifoil_executable, MomentTargetMiss,
)
from studies.verification import cfd_results

AIRFOIL_PLOT = os.environ.get("PLOT", "0").strip()
REFERENCE_DIR = Path(os.environ.get(
    "SEED_REFERENCE_AIRFOIL_DIR", str(STUDY_DIR / "reference_airfoils")
))

METHOD_LABELS = {
    "parsec": "PARSEC", "cst": "CST", "bspline": "B-Splines",
    "hickshenne": "Hicks-Henne", "ffd": "FFD",
}
OPTIMIZER_LABELS = {
    "ga": "GA", "pso": "PSO", "de": "DE", "cmaes": "CMA-ES", "abc": "ABC",
}
METHOD_COLORS = {
    "parsec": "#1f77b4", "cst": "#ff7f0e", "bspline": "#2ca02c",
    "hickshenne": "#d62728", "ffd": "#9467bd",
}
HEATMAP_FONT_SIZE = float(os.environ.get("PLOT_HEATMAP_FONT_SIZE", "16"))
HEATMAP_CMAP = os.environ.get(
    "PLOT_HEATMAP_CMAP", "RdYlGn_r" if METRIC == "objective" else "RdYlGn"
)
CAUCHY_HEATMAP_CMAP = os.environ.get("PLOT_CAUCHY_HEATMAP_CMAP", "bwr")
CONV_FONT_SIZE = float(os.environ.get("PLOT_CONV_FONT_SIZE", "13"))
CONV_TICK_SIZE = float(os.environ.get("PLOT_CONV_TICK_FONT_SIZE", "10"))
CONV_PANEL_SIZE = float(os.environ.get("PLOT_CONV_PANEL_FONT_SIZE", "13"))
CONV_LEGEND_SIZE = float(os.environ.get("PLOT_CONV_LEGEND_FONT_SIZE", "13"))
CONV_LINEWIDTH = float(os.environ.get("PLOT_CONV_LINEWIDTH", "2"))
CONV_Z_MINOR_GRID = 0.25
CONV_Z_MAJOR_GRID = 0.5
CONV_Z_MINOR_TICK = 1.5
CONV_Z_CURVE = 2.0
CONV_Z_LABEL = 5.0
CONV_Z_MAJOR_TICK = 6.0
CONV_Z_SPINE = 7.0
CONV_XSCALE = os.environ.get("PLOT_CONV_XSCALE", "log").strip().lower()
CONV_YLABEL = os.environ.get(
    "PLOT_CONV_YLABEL", r"Best-historic objective, $\mathcal{F}^*$"
)
AIRFOIL_TICK_SIZE = float(os.environ.get("PLOT_AIRFOIL_TICK_FONT_SIZE", "16"))
AIRFOIL_LEGEND_SIZE = float(os.environ.get(
    "PLOT_AIRFOIL_LEGEND_FONT_SIZE",
    "24",
))
AIRFOIL_METHOD_FONT_SIZE = float(os.environ.get(
    "PLOT_AIRFOIL_METHOD_FONT_SIZE", "20"
))
AIRFOIL_ANNOTATION_SIZE = float(os.environ.get(
    "PLOT_AIRFOIL_ANNOTATION_FONT_SIZE", "16"
))
AIRFOIL_LINEWIDTH = float(os.environ.get("PLOT_AIRFOIL_LINEWIDTH", "2"))
def heatmap_limits(summary: pd.DataFrame) -> tuple[float, float]:
    lower = os.environ.get("PLOT_HEATMAP_VMIN")
    upper = os.environ.get("PLOT_HEATMAP_VMAX")
    if lower is not None and upper is not None:
        return float(lower), float(upper)
    column = "mean_final_objective" if METRIC == "objective" else "mean_drag_reduction_percent"
    values = pd.to_numeric(summary[column], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return 0.0, 1.0
    vmin, vmax = float(values.min()), float(values.max())
    if np.isclose(vmin, vmax):
        pad = max(1.0, abs(vmin) * 0.05)
        return vmin - pad, vmax + pad
    return vmin, vmax


def cauchy_heatmap_limits(summary: pd.DataFrame) -> tuple[float, float]:
    lower = os.environ.get("PLOT_CAUCHY_HEATMAP_VMIN")
    upper = os.environ.get("PLOT_CAUCHY_HEATMAP_VMAX")
    if lower is not None and upper is not None:
        return float(lower), float(upper)
    values = pd.to_numeric(
        summary["iterations_to_converge"], errors="coerce"
    ).to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return 1.0, 2.0
    vmin, vmax = float(values.min()), float(values.max())
    if np.isclose(vmin, vmax):
        return max(1.0, vmin - 1.0), vmax + 1.0
    return vmin, vmax


def matrix_values(summary: pd.DataFrame, n: int, column: str) -> np.ndarray:
    matrix = np.full((len(METHODS), len(OPTIMIZERS)), np.nan)
    selected = summary[summary["n_points"] == n].set_index(["method", "optimizer"])
    for i, method in enumerate(METHODS):
        for j, optimizer in enumerate(OPTIMIZERS):
            matrix[i, j] = float(selected.loc[(method, optimizer), column])
    return matrix


def plot_matrix(
    summary: pd.DataFrame, n: int, limits: tuple[float, float],
    *, iterations: bool = False, verified: bool = False,
) -> None:
    objective = METRIC == "objective" and not iterations
    if iterations:
        mean_column = "iterations_to_converge"
        cmap = CAUCHY_HEATMAP_CMAP
    else:
        mean_column = "mean_final_objective" if objective else "mean_drag_reduction_percent"
        std_column = "std_final_objective" if objective else "std_drag_reduction_percent"
        std = matrix_values(summary, n, std_column)
        cmap = HEATMAP_CMAP
    values = matrix_values(summary, n, mean_column)
    display = np.full((len(METHODS) + 1, len(OPTIMIZERS) + 1), np.nan)
    display[:-1, :-1] = values
    for i in range(len(METHODS)):
        finite = values[i, np.isfinite(values[i])]
        if finite.size:
            display[i, -1] = finite.mean()
    for j in range(len(OPTIMIZERS)):
        finite = values[np.isfinite(values[:, j]), j]
        if finite.size:
            display[-1, j] = finite.mean()
    finite = values[np.isfinite(values)]
    if finite.size:
        display[-1, -1] = finite.mean()

    fig, ax = plt.subplots(figsize=(9.4, 6.7))
    image = ax.imshow(
        np.ma.masked_invalid(display), cmap=cmap,
        aspect="auto", vmin=limits[0], vmax=limits[1],
    )
    xlabels = [OPTIMIZER_LABELS[name] for name in OPTIMIZERS] + ["Average"]
    ylabels = [METHOD_LABELS[name] for name in METHODS] + ["Average"]
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_xticklabels(
        xlabels, fontweight="bold", fontsize=HEATMAP_FONT_SIZE,
        rotation=30, ha="right", rotation_mode="anchor",
    )
    ax.set_yticklabels(
        ylabels, fontweight="bold", fontsize=HEATMAP_FONT_SIZE,
        rotation=30, ha="right", va="center", rotation_mode="anchor",
    )
    ax.set_xticks(np.arange(-0.5, len(xlabels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ylabels), 1), minor=True)
    ax.grid(which="minor", color="black", linestyle="-", linewidth=0.9)
    ax.axvline(len(OPTIMIZERS) - 0.5, color="black", linewidth=4.0)
    ax.axhline(len(METHODS) - 0.5, color="black", linewidth=4.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", which="major", length=0, pad=7, width=1.4)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)

    for i in range(len(ylabels)):
        for j in range(len(xlabels)):
            mean = display[i, j]
            if np.isfinite(mean):
                if i == len(METHODS) or j == len(OPTIMIZERS):
                    label = (
                        f"{mean:.0f}" if iterations else
                        f"{mean:.5f}" if objective else f"{mean:.1f}%"
                    )
                elif iterations:
                    label = f"{mean:.0f}"
                else:
                    label = (
                        f"{mean:.5f}\n\u00b1 {std[i, j]:.5f}" if objective
                        else f"{mean:.1f}%\n\u00b1 {std[i, j]:.1f}"
                    )
            else:
                label = "-\n-"
            color = "black"
            if iterations and np.isfinite(mean):
                red, green, blue, _ = image.cmap(image.norm(mean))
                if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45:
                    color = "white"
            ax.text(
                j, i, label, ha="center", va="center", color=color,
                fontsize=HEATMAP_FONT_SIZE, fontweight="bold", linespacing=1.05,
            )

    bar = fig.colorbar(image, ax=ax)
    bar.ax.set_xlabel(
        "Iterations to\nconvergence" if iterations else
        "Mean final\nobjective" if objective else "Objective\nreduction",
        fontweight="bold", fontsize=HEATMAP_FONT_SIZE, labelpad=12,
    )
    bar.outline.set_linewidth(1.4)
    bar.ax.tick_params(width=1.4, labelsize=HEATMAP_FONT_SIZE)
    for tick in bar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    fig.tight_layout()
    if iterations:
        name = (
            f"matrix_iterations_{STUDY_CASE}.png" if STUDY_CASE else
            f"iterations_to_convergence_matrix_{n}point.png"
        )
    else:
        name = f"matrix_{STUDY_CASE}.png" if STUDY_CASE else f"final_results_matrix_{n}point.png"
    if verified:
        name = "matrix_cfd_constrained.png"
    output = OUTPUT_DIR / name
    fig.savefig(output, dpi=220)
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(pdf_output)
    plt.close(fig)
    print(f"Saved matrix: {output}")
    print(f"Saved PDF: {pdf_output}")


def plot_wide_convergence(curves: pd.DataFrame, n: int) -> None:
    if CONV_XSCALE not in {"linear", "log"}:
        raise ValueError("PLOT_CONV_XSCALE must be 'linear' or 'log'")
    data = curves[curves["n_points"] == n]
    ylim = (0.03, 0.05)
    fig, axes = plt.subplots(
        1, len(OPTIMIZERS), figsize=(11.5, 4.2), sharex=True, sharey=True,
    )
    plotted_methods = set()
    for ax, optimizer in zip(axes, OPTIMIZERS):
        optimizer_data = data[data["optimizer"] == optimizer]
        for method in METHODS:
            curve = optimizer_data[optimizer_data["method"] == method]
            if curve.empty:
                continue
            curve = curve[curve["generation"] >= CONV_XMIN]
            if curve.empty:
                continue
            curve = curve.sort_values("generation", kind="mergesort")
            ax.plot(
                curve["generation"], curve["mean_best_fitness"],
                linewidth=CONV_LINEWIDTH, color=METHOD_COLORS[method],
                linestyle="-", zorder=CONV_Z_CURVE,
            )
            plotted_methods.add(method)
        if CONV_XSCALE == "log":
            ax.set_xscale("log")
            ticks = np.array([1, 10, 100, 500], dtype=float)
            ax.set_xticks(ticks[(ticks >= CONV_XMIN) & (ticks <= CONV_XMAX)])
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        else:
            first_tick = np.ceil(CONV_XMIN / 100.0) * 100.0
            ax.set_xticks(np.arange(first_tick, CONV_XMAX + 1.0e-9, 100.0))
        ax.set_xlim(CONV_XMIN, CONV_XMAX)
        if ylim is not None:
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        if ax is axes[0]:
            ax.set_ylabel(CONV_YLABEL, fontsize=CONV_FONT_SIZE, labelpad=8)
        ax.minorticks_on()
        if CONV_XSCALE == "log":
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(False, which="both")
        xlow, xhigh = ax.get_xlim()
        ylow, yhigh = ax.get_ylim()
        for minor, color, width, zorder in (
            (False, "#cbd2d9", 0.75, CONV_Z_MAJOR_GRID),
            (True, "#e6e9ed", 0.45, CONV_Z_MINOR_GRID),
        ):
            for x in ax.get_xticks(minor=minor):
                if xlow < x < xhigh:
                    ax.axvline(x, color=color, linewidth=width, zorder=zorder)
            for y in ax.get_yticks(minor=minor):
                if ylow < y < yhigh:
                    ax.axhline(y, color=color, linewidth=width, zorder=zorder)
        ax.tick_params(
            axis="both", which="major", direction="in",
            width=1.2, length=4, labelsize=CONV_TICK_SIZE,
            top=False, right=False, zorder=CONV_Z_MAJOR_TICK,
        )
        ax.tick_params(
            axis="both", which="minor", direction="in", color="#aeb8c2",
            bottom=False, left=False, top=False, right=False,
        )
        x_minor = np.asarray(ax.get_xticks(minor=True), dtype=float)
        x_minor = x_minor[(xlow < x_minor) & (x_minor < xhigh)]
        y_minor = np.asarray(ax.get_yticks(minor=True), dtype=float)
        y_minor = y_minor[(ylow < y_minor) & (y_minor < yhigh)]
        ax.plot(
            x_minor, np.zeros_like(x_minor), linestyle="none", marker=TICKUP,
            markersize=2.5, markeredgewidth=0.7, color="#aeb8c2",
            transform=ax.get_xaxis_transform(), zorder=CONV_Z_MINOR_TICK,
        )
        ax.plot(
            np.zeros_like(y_minor), y_minor, linestyle="none", marker=TICKRIGHT,
            markersize=2.5, markeredgewidth=0.7, color="#aeb8c2",
            transform=ax.get_yaxis_transform(), zorder=CONV_Z_MINOR_TICK,
        )
        ax.xaxis.set_zorder(CONV_Z_MAJOR_TICK)
        ax.yaxis.set_zorder(CONV_Z_MAJOR_TICK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.25)
        ax.spines["bottom"].set_linewidth(1.25)
        ax.spines["left"].set_zorder(CONV_Z_SPINE)
        ax.spines["bottom"].set_zorder(CONV_Z_SPINE)
        ax.text(
            0.04, 0.02, OPTIMIZER_LABELS[optimizer],
            transform=ax.transAxes, ha="left", va="bottom",
            fontweight="bold", fontsize=CONV_PANEL_SIZE, zorder=CONV_Z_LABEL,
            bbox={"facecolor": "white", "edgecolor": "none",
                  "boxstyle": "square,pad=0.2"},
        )
        if optimizer_data.empty:
            ax.text(
                0.5, 0.5, "no completed runs yet", transform=ax.transAxes,
                ha="center", va="center", color="#6b7280",
            )

    fig.supxlabel("Iteration", fontweight="bold", fontsize=CONV_FONT_SIZE, y=0.125)
    if plotted_methods:
        handles = [
            Patch(facecolor=METHOD_COLORS[method], edgecolor="none",
                  label=METHOD_LABELS[method])
            for method in METHODS if method in plotted_methods
        ]
        legend = fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025),
            ncol=len(handles), frameon=False, handlelength=1.5, handleheight=0.75,
            columnspacing=1.35, borderaxespad=0.0,
        )
        for label in legend.get_texts():
            label.set_fontweight("bold")
            label.set_fontsize(CONV_LEGEND_SIZE)
    fig.align_ylabels(axes)
    fig.subplots_adjust(
        left=0.085, right=0.995, top=0.90,
        bottom=0.27 if plotted_methods else 0.17, wspace=0.22,
    )
    name = (
        f"conv_{STUDY_CASE}.png" if STUDY_CASE
        else f"convergence_by_optimizer_wide_seed_mean_{n}point.png"
    )
    output = OUTPUT_DIR / name
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.08)
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(pdf_output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved wide convergence: {output}")
    print(f"Saved PDF: {pdf_output}")


def airfoil_comparison_label(optimized: dict, baseline: dict | None) -> str:
    label = (
        rf"$\alpha_{{\mathrm{{opt.}}}}$ = {optimized['aoa']:.3f}$^\circ$" "\n"
        rf"$C_{{D,\mathrm{{opt.}}}}$ = {optimized['cd']:.5f}"
    )
    return label


def plot_airfoils(
    runs: dict[tuple[int, str, str], list[Run]], n: int
) -> None:
    baseline_path = REFERENCE_DIR / "DAE11.dat"
    if not baseline_path.is_file():
        raise SystemExit(f"Missing reference airfoil for PLOT={AIRFOIL_PLOT}: {baseline_path}")
    baseline = load_airfoil(baseline_path)

    combos = {
        (method, optimizer): best_airfoil_for_case(runs[(n, method, optimizer)])
        for method in METHODS for optimizer in OPTIMIZERS
    }
    selected = combos
    fig, axes = plt.subplots(
        len(METHODS), len(OPTIMIZERS), figsize=(21, 10.6),
        sharex=True, sharey=True, squeeze=False,
    )
    plot_choices = [
        (method, optimizer, selected[(method, optimizer)])
        for method in METHODS for optimizer in OPTIMIZERS
    ]
    operating_points = {}
    if any(pick is not None for _, _, pick in plot_choices):
        binary = raifoil_executable()
        for method, optimizer, pick in plot_choices:
            if pick is None:
                continue
            settings = airfoil_eval_settings(pick)
            try:
                optimized = evaluate_airfoil_cd(pick["path"], settings, binary)
            except MomentTargetMiss as exc:
                print(f"WARNING: {method}/{optimizer}: {exc}; keeping geometry without annotation.")
                continue
            operating_points[(method, optimizer)] = optimized, None
            print(f"{METHOD_LABELS[method]}/{OPTIMIZER_LABELS[optimizer]}: "
                  f"optimized AoA={optimized['aoa']:.6f} deg, Cd={optimized['cd']:.8f}")
            if not np.isclose(optimized["cd"], pick["cd"], rtol=0.01, atol=1e-4):
                print(
                    f"WARNING: re-evaluated Cd {optimized['cd']:.8f} differs "
                    f"from recorded Cd {pick['cd']:.8f} for {pick['path']}"
                )

    visible_picks = combos.values()
    all_z = [baseline[1]]
    all_z.extend(pick["z"] for pick in visible_picks if pick is not None)
    z = np.concatenate(all_z)
    pad = max(0.008, 0.08 * (float(z.max()) - float(z.min())))
    top_pad = 12
    ylim = (float(z.min()) - pad, float(z.max()) + top_pad * pad)

    for i, method in enumerate(METHODS):
        for j, optimizer in enumerate(OPTIMIZERS):
            ax = axes[i, j]
            ax.plot(
                *baseline, color="black",
                linestyle="-",
                linewidth=1.45, alpha=1.0,
                zorder=1,
            )
            pick = selected[(method, optimizer)]
            if pick is not None:
                ax.plot(
                    pick["x"], pick["z"],
                    color="#d62728",
                    linewidth=AIRFOIL_LINEWIDTH, zorder=3,
                )
                print(
                    f"Airfoil {METHOD_LABELS[method]}/{OPTIMIZER_LABELS[optimizer] if AIRFOIL_PLOT == '25' else OPTIMIZER_LABELS[selected[method][0]]}: "
                    f"seed={pick['seed']} generation={pick['generation']} "
                    f"Cd={pick['cd']:.8g} {pick['path']}"
                )
            else:
                label = "No feasible airfoil"
            if i == len(METHODS) - 1:
                ax.text(
                    0.5, -0.13, OPTIMIZER_LABELS[optimizer],
                    transform=ax.transAxes, ha="center", va="top",
                    clip_on=False,
                    fontsize=AIRFOIL_METHOD_FONT_SIZE, fontweight="bold",
                )
            if j == 0:
                ax.text(
                    -0.04, 0.5, METHOD_LABELS[method],
                    transform=ax.transAxes, ha="right", va="center",
                    rotation=30, rotation_mode="anchor", clip_on=False,
                    fontsize=AIRFOIL_METHOD_FONT_SIZE, fontweight="bold",
                )
            if pick is None:
                ax.text(
                    0.5, 0.5, label, transform=ax.transAxes,
                    ha="center", va="center", fontsize=AIRFOIL_TICK_SIZE,
                )
            elif (method, optimizer) in operating_points:
                ax.annotate(
                    airfoil_comparison_label(
                        *operating_points[(method, optimizer)]
                    ),
                    xy=(0.98, float(z.max())), xycoords=("axes fraction", "data"),
                    xytext=(0, 9), textcoords="offset points",
                    ha="right", va="bottom", annotation_clip=False,
                    fontsize=AIRFOIL_ANNOTATION_SIZE * 1.25,
                    fontweight="bold", linespacing=1.15,
                )
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    handles = [
        Patch(
            facecolor="#d62728",
            edgecolor="none",
            label="Optimized airfoil",
        ),
        Patch(facecolor="black", edgecolor="none", label="DAE11 baseline"),
    ]
    legend = fig.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2, frameon=False, fontsize=AIRFOIL_LEGEND_SIZE,
        handlelength=1.5, handleheight=0.75,
        columnspacing=1.35, borderaxespad=0.0,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.93,
        bottom=0.15,
        wspace=0.03,
        hspace=0.05,
    )
    suffix = f"_{STUDY_CASE}" if STUDY_CASE else ""
    output = OUTPUT_DIR / f"airfoils_{AIRFOIL_PLOT}{suffix}.png"
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.08)
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(pdf_output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {AIRFOIL_PLOT}-airfoil comparison: {output}")
    print(f"Saved PDF: {pdf_output}")



def verified_matrix(root):
    from argparse import Namespace
    args = Namespace(target_cl=1.25, cl_tolerance=.01, require_converged=False)
    records = cfd_results.scan(root, [STUDY_CASE], args, cfd_results.BASELINE_CD)
    if not records:
        raise SystemExit(f"No CFD records under {root}")
    pd.DataFrame(records).to_csv(OUTPUT_DIR / "cl_audit.csv", index=False)
    cells = pd.DataFrame(cfd_results.summarize(records, STUDY_CASE)).rename(columns={
        "mean_reduction_percent": "mean_drag_reduction_percent",
        "std_reduction_percent": "std_drag_reduction_percent",
    })
    cells["n_points"] = 1
    cells.to_csv(OUTPUT_DIR / "cfd_cell_statistics.csv", index=False)
    plot_matrix(cells, 1, heatmap_limits(cells), verified=True)


def main():
    if AIRFOIL_PLOT not in {"0", "25"}:
        raise SystemExit("Use PLOT=25 for Figure 7 or PLOT=0 to skip it.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if os.getenv("CFD_GEOMETRIES"):
        verified_matrix(Path(os.environ["CFD_GEOMETRIES"]).resolve())
        if os.getenv("CFD_ONLY") == "1":
            return
    points = (1,)
    seeds = discover_seeds()
    if not seeds:
        raise SystemExit(f"No seed directories found under {STUDY_DIR / STUDY_GLOB}")

    runs = collect_runs(seeds, points)
    matrix = build_matrix_summary(runs, points)
    curves = build_convergence_summary(runs)
    cauchy = build_cauchy_summary(runs, curves)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(OUTPUT_DIR / "final_results_matrix_summary.csv", index=False)
    cauchy.to_csv(OUTPUT_DIR / "convergence_cauchy_seed_summary.csv", index=False)

    limits = heatmap_limits(matrix)
    cauchy_limits = cauchy_heatmap_limits(cauchy)
    for n in points:
        plot_matrix(matrix, n, limits)
        plot_matrix(cauchy, n, cauchy_limits, iterations=True)
        plot_wide_convergence(curves, n)
        if AIRFOIL_PLOT != "0":
            plot_airfoils(runs, n)
    print(f"Aggregated seeds: {', '.join(str(seed) for seed, _ in seeds)}")
    print(f"Wrote matrix and Cauchy CSVs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
