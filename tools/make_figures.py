# -*- coding: utf-8 -*-
"""Regenerates every figure in assets/ from the result tables in results/.

    python tools/make_figures.py

Needs only numpy and matplotlib. Each figure is drawn twice, for GitHub's light
and dark themes, in the colour palette of the dissertation itself. The banner's
glucose trace is illustrative; every chart is drawn from the results files.
"""
from __future__ import annotations
import csv
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "assets")

# the dissertation's own colours: inkblue 0A1F2E, tealx 12718F, crimx B3122A, softbg EEF5FA, rulegrey 9AAEB8
THEMES = {
    "light": dict(bg="#FFFFFF", fg="#0A1F2E", muted="#55656F", other="#9AAEB8", grid="#E6ECEF",
                  accent="#12718F", soft="#DCEDF3", warn="#B3122A", band="#EEF5FA"),
    "dark": dict(bg="#0D1117", fg="#E6EDF3", muted="#9AAEB8", other="#5D6F7A", grid="#1C2730",
                 accent="#4FB3D1", soft="#13303A", warn="#F0566A", band="#0E1C27"),
}

NAMES = {"LatentNODE": "Latent NODE", "NeuralODE": "Neural ODE", "ODE-RNN": "ODE-RNN",
         "GRU-ODE": "GRU-ODE", "LSTM": "LSTM", "BiLSTM": "BiLSTM", "GRU": "GRU",
         "Transformer": "Transformer", "TCN": "TCN"}
HORIZON = ["RMSE@30", "RMSE@60", "RMSE@90", "RMSE@120"]
MINUTES = [30, 60, 90, 120]


def pick(*names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), names[-1])


SERIF = pick("Georgia", "Cambria", "DejaVu Serif")
SANS = pick("Segoe UI", "Calibri", "DejaVu Sans")


def table(name):
    with open(os.path.join(RES, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    """'15.82 +/- 2.64' -> 15.82"""
    return float(re.match(r"\s*([-\d.]+)", str(v)).group(1))


def style(t):
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": SANS, "font.size": 10,
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["fg"], "axes.labelcolor": t["muted"], "axes.edgecolor": t["grid"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.8,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": t["fg"],
        "axes.titlelocation": "left", "axes.titlepad": 9,
        "mathtext.fontset": "cm", "legend.frameon": False,
    })


def heading(fig, t, title, subtitle, y=1.0):
    fig.text(0.012, y + 0.075, title, family=SERIF, fontsize=15, color=t["fg"], va="bottom")
    fig.text(0.012, y + 0.015, subtitle, fontsize=9.5, color=t["muted"], va="bottom")


def spread(values, gap):
    """Label positions for line ends, pushed apart so neighbours are at least gap apart."""
    order = np.argsort(values)
    pos = np.array(values, float)
    for a, b in zip(order[:-1], order[1:]):
        pos[b] = max(pos[b], pos[a] + gap)
    return pos


def save(fig, name, theme):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}-{theme}.png"), dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────── banner
def banner(t, theme):
    fig = plt.figure(figsize=(10, 3.4))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_axis_off()
    bg.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", extent=[0, 1, 0, 1],
              cmap=LinearSegmentedColormap.from_list("b", [t["bg"], t["band"]]))
    bg.add_patch(plt.Rectangle((0.034, 0.13), 0.0045, 0.74, color=t["accent"]))
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)

    x0 = 0.058
    fig.text(x0, 0.80, "MSc DISSERTATION   ·   LONDON SOUTH BANK UNIVERSITY   ·   2026",
             color=t["accent"], fontsize=8, fontweight="bold")
    fig.text(x0, 0.605, "Latent Neural ODEs for", family=SERIF, fontsize=25, color=t["fg"])
    fig.text(x0, 0.455, "Hypoglycaemia Prediction", family=SERIF, fontsize=25, color=t["fg"])
    fig.text(x0, 0.36, "in type 1 diabetes, from real world continuous glucose monitoring",
             fontsize=10, color=t["muted"])
    fig.text(x0, 0.185,
             r"$\frac{d\mathbf{z}}{dt} = f\,(\mathbf{z},\mathbf{z}_p)\;+\;g\,(\mathbf{z},\mathbf{e}(t),\mathbf{z}_p)$",
             fontsize=15, color=t["accent"])
    fig.text(x0, 0.065, "Muhammad Zaid Suhail      supervised by Dr Enrico Grisan", fontsize=9, color=t["fg"])

    ax = fig.add_axes([0.62, 0.16, 0.345, 0.66])
    ax.set_facecolor("none")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    g = lambda x: 118 - 0.95 * x - 0.0035 * x ** 2          # an illustrative trace, not patient data
    tp, tf = np.arange(-60, 1, 5), np.arange(0, 61, 5)
    past = g(tp) + 3.0 * np.sin(tp / 9.0)
    past[-1] = g(0)
    fut = g(tf)
    cross = (-0.95 + np.sqrt(0.95 ** 2 + 4 * 0.0035 * 48)) / (2 * 0.0035)
    ax.axhspan(36, 70, color=t["warn"], alpha=0.07, lw=0)
    ax.axhline(70, color=t["warn"], lw=1.1)
    ax.text(-60, 72.5, "70 mg/dL", color=t["warn"], fontsize=7.5, va="bottom")
    ax.axvline(0, color=t["muted"], lw=0.9, ls=(0, (2, 3)))
    ax.plot(tp, past, color=t["fg"], lw=1.6)
    ax.scatter(tp, past, s=10, color=t["fg"], zorder=3)
    ax.plot(tf, fut, color=t["accent"], lw=2.2)
    ax.scatter(tf[1:], fut[1:], s=13, facecolor=t["bg"], edgecolor=t["accent"], lw=1.2, zorder=3)
    ax.scatter([cross], [70], s=70, facecolor="none", edgecolor=t["warn"], lw=1.6, zorder=4)
    ax.text(cross - 2, 58, f"warning, {5 * round(cross / 5):.0f} min ahead", color=t["warn"],
            fontsize=7.5, ha="right", va="top")
    ax.text(-30, g(-30) + 14, "measured", color=t["muted"], fontsize=8, ha="center")
    ax.text(30, g(30) + 14, "forecast", color=t["accent"], fontsize=8, ha="center", fontweight="bold")
    ax.set_xlim(-62, 62)
    ax.set_ylim(36, 182)
    ax.set_yticks([])
    ax.set_xticks([-60, 0, 60], ["60 min ago", "now", "in 60 min"])
    ax.tick_params(axis="x", colors=t["muted"], labelsize=8)
    fig.savefig(os.path.join(OUT, f"banner-{theme}.png"), dpi=200)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────── benchmark
def benchmark(t, theme):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (ds, label, n) in zip(axes, [("AZ", "AZT1D", 25), ("OHIO", "OhioT1DM", 12)]):
        acc = table(f"S3_{ds}_accuracy.csv")
        p = {r["ours vs"]: float(r["RMSE p@30"]) for r in table(f"S3_{ds}_significance.csv")}
        acc = sorted(acc, key=lambda r: -num(r["RMSE@30"]))          # best at the top
        vals = [num(r["RMSE@30"]) for r in acc]
        for y, (r, v) in enumerate(zip(acc, vals)):
            ours = r["Model"] == "LatentNODE"
            ns = (not ours) and p.get(r["Model"], 0.0) >= 0.05
            if ours:
                ax.axhspan(y - 0.42, y + 0.42, color=t["soft"], lw=0, zorder=0)
                ax.scatter(v, y, s=120, color=t["accent"], zorder=3)
            elif ns:
                ax.scatter(v, y, s=62, facecolor=t["bg"], edgecolor=t["other"], lw=1.7, zorder=3)
            else:
                ax.scatter(v, y, s=62, color=t["other"], zorder=3)
            ax.text(v + 0.11, y, f"{v:.2f}", va="center", fontsize=9,
                    color=t["fg"] if ours else t["muted"], fontweight="bold" if ours else "normal")
        ax.set_yticks(range(len(acc)), [NAMES[r["Model"]] for r in acc])
        for lab, r in zip(ax.get_yticklabels(), acc):
            if r["Model"] == "LatentNODE":
                lab.set_color(t["accent"])
                lab.set_fontweight("bold")
        ax.set_xlim(np.floor(min(vals) - 0.5), max(vals) + 0.75)
        ax.set_ylim(-0.6, len(acc) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{label}   ·   {n} people")
        ax.set_xlabel("RMSE at 30 min (mg/dL), lower is better")
    fig.tight_layout(w_pad=3)
    heading(fig, t, "Forecast error against eight baselines",
            "Same inputs, same training budget, every model. Hollow markers are not significantly "
            "different from the Latent NODE (paired Wilcoxon, p ≥ 0.05).")
    save(fig, "benchmark", theme)


# ─────────────────────────────────────────────────────────────── personalisation
def personalisation(t, theme):
    d = table("S6_cross_dataset.csv")
    fig, ax = plt.subplots(figsize=(9, 4.3))
    marks = {"LSTM": "s", "GRU": "^", "Transformer": "D", "LatentNODE": "o"}
    ends, labels, colours, weights = [], [], [], []
    for m in ["LSTM", "GRU", "Transformer", "LatentNODE"]:
        s = sorted((r for r in d if r["Model"] == m), key=lambda r: int(r["K"]))
        k = [int(r["K"]) for r in s]
        y = [float(r["RMSE@30"]) for r in s]
        ours = m == "LatentNODE"
        col = t["accent"] if ours else t["other"]
        ax.plot(k, y, color=col, lw=3 if ours else 1.6, marker=marks[m], ms=8 if ours else 5.5,
                mfc=col if ours else t["bg"], mec=col, mew=1.5, zorder=3 if ours else 2)
        ends.append(y[-1])
        labels.append("Latent NODE   adapts 8 numbers" if ours else f"{m}   fine tunes every weight")
        colours.append(t["accent"] if ours else t["muted"])
        weights.append("bold" if ours else "normal")
    for yv, lab, c, w in zip(spread(ends, 0.55), labels, colours, weights):
        ax.text(7.25, yv, lab, color=c, fontweight=w, va="center", fontsize=9)
    ax.set_xticks([0, 1, 3, 7], ["none", "1 day", "3 days", "7 days"])
    ax.set_xlim(-0.3, 10.6)
    ax.set_xlabel("Data from the new person used for adaptation")
    ax.set_ylabel("RMSE at 30 min (mg/dL)")
    ax.grid(axis="x", visible=False)
    heading(fig, t, "Personalising to people the model has never seen",
            "Trained on OhioT1DM, moved to 25 people in AZT1D. Only the Latent NODE improves with every "
            "extra day; fine tuning leaves each baseline worse than where it started.")
    save(fig, "personalisation", theme)


# ─────────────────────────────────────────────────────────────── pooling
def pooling(t, theme):
    d = table("S5_individual_vs_population.csv")
    rows = [("LatentNODE", 7), ("LatentNODE", 15), ("LSTM", 7), ("LSTM", 15)]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for i, (m, days) in enumerate(rows):
        sel = [r for r in d if r["Model"] == m and int(r["training days"]) == days]
        ind = next(float(r["RMSE@60"]) for r in sel if r["setup"].startswith("individual"))
        sha = next(float(r["RMSE@60"]) for r in sel if r["setup"].startswith("population"))
        y = len(rows) - 1 - i
        ours = m == "LatentNODE"
        col = t["accent"] if ours else t["muted"]
        ax.annotate("", xy=(sha, y), xytext=(ind, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, shrinkA=7, shrinkB=8,
                                    mutation_scale=13))
        ax.scatter(ind, y, s=75, facecolor=t["bg"], edgecolor=t["other"], lw=1.8, zorder=3)
        ax.scatter(sha, y, s=105 if ours else 75, color=col, zorder=3)
        ax.text(ind + 0.17, y, f"{ind:.2f}", va="center", fontsize=9, color=t["muted"])
        ax.text(sha - 0.17, y, f"{sha:.2f}", va="center", ha="right", fontsize=9, color=col,
                fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(rows))[::-1], [f"{NAMES[m]}   {k} days per person" for m, k in rows])
    for lab, (m, _) in zip(ax.get_yticklabels(), rows):
        if m == "LatentNODE":
            lab.set_color(t["accent"])
            lab.set_fontweight("bold")
    ax.set_xlim(29.3, 37.2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE at 60 min on OhioT1DM (mg/dL)")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, mfc=t["bg"], mec=t["other"], mew=1.8,
                              label="one model per person"),
                       Line2D([], [], ls="", marker="o", ms=8, color=t["accent"],
                              label="one shared model, conditioned on the patient vector")],
              loc="lower right", fontsize=8.5, labelcolor=t["muted"], bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    heading(fig, t, "One shared model beats one model per person",
            "Pooling with an 8 number patient vector helps at every data budget. The shared model on "
            "7 days per person beats per person models on 15.", y=1.07)
    save(fig, "pooling", theme)


# ─────────────────────────────────────────────────────────────── horizon
def horizon(t, theme):
    d = [r for r in table("S4_extrapolation.csv") if r["mode"] == "chained"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (ds, label) in zip(axes, [("AZ", "AZT1D"), ("OHIO", "OhioT1DM")]):
        s = [r for r in d if r["dataset"] == ds]
        base = [r for r in s if r["Model"] != "LatentNODE"]
        best = min(base, key=lambda r: float(r["RMSE@120"]))
        for r in base:
            ax.plot(MINUTES, [float(r[c]) for c in HORIZON], color=t["other"], lw=1.2, zorder=2)
        ours = next(r for r in s if r["Model"] == "LatentNODE")
        ax.plot(MINUTES, [float(ours[c]) for c in HORIZON], color=t["accent"], lw=3, marker="o", ms=6, zorder=3)
        pos = spread([float(ours["RMSE@120"]), float(best["RMSE@120"])], 1.5)
        ax.text(124, pos[0], "Latent NODE", color=t["accent"], fontweight="bold", va="center", fontsize=9)
        ax.text(124, pos[1], f"best baseline, {NAMES[best['Model']]}", color=t["muted"], va="center", fontsize=9)
        ax.set_xticks(MINUTES, [f"{h} min" for h in MINUTES])
        ax.axvspan(25, 60, color=t["soft"], alpha=0.6, lw=0, zorder=0)
        ax.set_xlim(25, 152)
        ax.set_title(label)
        ax.set_ylabel("RMSE (mg/dL)")
        ax.grid(axis="x", visible=False)
    for ax in axes:
        ax.text(42.5, ax.get_ylim()[1], "trained\nhorizon", ha="center", va="top", fontsize=8, color=t["muted"])
    fig.tight_layout(w_pad=3)
    heading(fig, t, "Forecasting past the 60 minute training horizon",
            "Every model rolled forward under one rule: predict an hour, then use it as the history "
            "for the next. Grey lines are the eight baselines.")
    save(fig, "horizon", theme)


# ─────────────────────────────────────────────────────────────── encoding window
def encoding(t, theme):
    s = [r for r in table("S4_extrapolation.csv") if r["dataset"] == "AZ" and r["Model"] == "LatentNODE"]
    naive = [float(c) for c in (next(r for r in s if "naive" in r["mode"])[h] for h in HORIZON)]
    fixed = [float(c) for c in (next(r for r in s if "fixed" in r["mode"])[h] for h in HORIZON)]
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.fill_between(MINUTES, fixed, naive, color=t["soft"], lw=0, zorder=1)
    ax.plot(MINUTES, naive, color=t["warn"], lw=2, ls=(0, (5, 3)), marker="o", ms=5.5, mfc=t["bg"], zorder=3)
    ax.plot(MINUTES, fixed, color=t["accent"], lw=3, marker="o", ms=6.5, zorder=3)
    ax.annotate("", xy=(120, fixed[-1]), xytext=(120, naive[-1]),
                arrowprops=dict(arrowstyle="<->", color=t["fg"], lw=1.2, shrinkA=6, shrinkB=6))
    ax.text(118, naive[-1] + 0.9, f"{naive[-1] - fixed[-1]:.1f} mg/dL recovered at 2 hours",
            ha="right", va="bottom", fontsize=9.5, color=t["fg"], fontweight="bold")
    ax.set_ylim(top=naive[-1] + 3.2)
    ax.text(124, naive[-1], "whole horizon in one window,\nas first evaluated", color=t["warn"], va="center",
            fontsize=9)
    ax.text(124, fixed[-1], "window held at its training\nlength, hour by hour", color=t["accent"], va="center",
            fontsize=9, fontweight="bold")
    ax.set_xticks(MINUTES, [f"{h} min" for h in MINUTES])
    ax.set_xlim(25, 150)
    ax.set_ylabel("RMSE on AZT1D (mg/dL)")
    ax.grid(axis="x", visible=False)
    heading(fig, t, "A silent evaluation error, found and fixed",
            "A bidirectional encoder given a longer window than in training drifts out of distribution. "
            "No error is raised; the numbers are simply worse.")
    save(fig, "encoding_window", theme)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        style(t)
        for draw in (banner, benchmark, personalisation, pooling, horizon, encoding):
            draw(t, theme)
    print("wrote", sorted(os.listdir(OUT)))
