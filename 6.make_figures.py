"""
Figures for the BLDC dataset descriptor (300 dpi PNG, no in-figure titles; captions carry the description).

  Fig. 1   dataset generation workflow                       needs: nothing
  Fig. 2   dataset overview (inputs, coverage, efficiency)   needs: BLDC_Dataset_v3_5000.csv
  Fig. 3   cross-validated R2 heat-map (inputs only)         needs: o8_CV_*.pkl           (ml_original8.py CV)
  Fig. 4   extrapolation in power                            needs: o8_X.pkl              (ml_original8.py X)
  Fig. S1  efficiency, predicted vs true (70:30 hold-out)    needs: o8_pred_eff.pkl, o8_H.pkl   (ml_original8.py H)
  Fig. S2  efficiency learning curves                        needs: o8_LC_0.pkl           (ml_original8.py LC 0)

Run from the folder that contains the CSV and the .pkl files written by ml_original8.py.
Requires: numpy, pandas, matplotlib.
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "figure.dpi": 100})
OUT = "figures"; os.makedirs(OUT, exist_ok=True)
DPI = 300
TEAL, ORANGE, GREY, RED, GREEN = "#1f6f8b", "#e08a1e", "#6b7280", "#c0392b", "#2e8b57"
MODELS = ["LR", "SVR", "DT", "RF", "XGBoost", "LightGBM", "AdaBoost", "ET"]
NAMES = {"LR": "Linear Regression", "SVR": "SVR", "DT": "Decision Tree", "RF": "Random Forest", "XGBoost": "XGBoost",
         "LightGBM": "LightGBM", "AdaBoost": "AdaBoost", "ET": "Extra Trees"}
TARGETS = ["Efficiency (eta) (%)", "Total Loss (W)", "Stator OD (Rso) (m)", "Stack Length (L) (m)",
           "Power Density (W/m^3)", "Power Input (kW)"]
TSHORT = ["Efficiency", "Total loss", "Stator outer radius", "Stack length", "Power density", "Input power (reference)"]


def logticks(ax):
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"]); ax.minorticks_off() if False else None
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def panel(ax, letter):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ------------------------------------------------------------------ Fig. 1
def fig1():
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, ax = plt.subplots(figsize=(7.4, 5.0)); ax.set_xlim(-0.15, 10.15); ax.set_ylim(0.1, 4.95); ax.axis("off")
    W, H = 2.2, 1.3

    def box(x, y, num, title, text, color=TEAL):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.3))
        ax.add_patch(FancyBboxPatch((x, y + H - 0.36), W, 0.36, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=color, lw=1.3))
        ax.text(x + 0.1, y + H - 0.18, f"{num}   {title}", color="white", fontsize=7.2, fontweight="bold", va="center")
        ax.text(x + W / 2, y + (H - 0.36) / 2, text, fontsize=6.5, ha="center", va="center", linespacing=1.45)

    def arrow(p, q, ls="-", color=GREY):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.2, color=color, linestyle=ls, shrinkA=0, shrinkB=0))

    X = [0.0, 2.6, 5.2, 7.8]; Y = [3.45, 1.85, 0.25]
    steps = {
        1: (X[0], Y[0], "Sample inputs", "15 independent inputs\nscrambled Sobol sequence\n(seed 2026)", TEAL),
        2: (X[1], Y[0], "Size the machine", r"$T = P/\omega_m$" + "\n" + r"$R_{ro}$, $L$ from shear stress $\sigma$" + "\n" + r"and aspect ratio $\lambda$ (D$^2$L)", TEAL),
        3: (X[2], Y[0], "Magnetic circuit", r"$g$, $l_m$, $B_g$, $\varphi_g$, back iron" + "\n" + r"turns $n_s$ from $V_{dc}$" + "\n" + r"$I_s$ and $I_{pk}$", TEAL),
        4: (X[3], Y[0], "Size the slot", r"$A_s = I_s/(k_{cp}J_d)$" + "\n" + r"conductor depth $d_3$ solved" + "\n" + r"$R_{so}$ derived", TEAL),
        5: (X[3], Y[1], "Losses, efficiency", r"$R_{ph}$, $L_{ph}$" + "\n" + r"$P_r$, $P_{cl}$, $P_{mech}$, $P_{stray}$" + "\n" + r"efficiency $\eta$", TEAL),
        6: (X[2], Y[1], "Feasibility filters", r"tip speed, $R_{ro}/R_{so}$," + "\n" + "heat density, back-EMF," + "\n" + "geometry", ORANGE),
        7: (X[1], Y[1], "Accepted design", "first 5,000 feasible designs\nof 8,486 Sobol candidates", TEAL),
        8: (X[0], Y[1], "Residual checks", "8 independent checks\non every record", TEAL),
        9: (X[0], Y[2], "Dataset", "94 columns: 15 inputs,\n8 constants, 60 derived,\n11 performance", GREEN),
        10: (X[1], Y[2], "Learnability check", "8 ML algorithms,\nsampled inputs only", GREEN)}
    for n, (x, y, t, s_, c) in steps.items():
        box(x, y, n, t, s_, color=c)
    g = 0.03
    for n in (1, 2, 3): arrow((steps[n][0] + W + g, steps[n][1] + H / 2), (steps[n + 1][0] - g, steps[n + 1][1] + H / 2))
    arrow((X[3] + W / 2, Y[0] - g), (X[3] + W / 2, Y[1] + H + g))                       # 4 -> 5
    for n in (5, 6, 7): arrow((steps[n][0] - g, steps[n][1] + H / 2), (steps[n + 1][0] + W + g, steps[n + 1][1] + H / 2))
    arrow((X[0] + W / 2, Y[1] - g), (X[0] + W / 2, Y[2] + H + g))                       # 8 -> 9
    arrow((X[0] + W + g, Y[2] + H / 2), (X[1] - g, Y[2] + H / 2))                       # 9 -> 10
    ax.add_patch(FancyBboxPatch((5.2, Y[2]), 4.8, H, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#fff6e8", ec=ORANGE, lw=1.1, linestyle="--"))
    ax.text(7.6, Y[2] + H / 2, "Rejected: 3,486 of 8,486 candidates\n(the next Sobol point is drawn instead)\nradius ratio 2,131 \u00b7 back-EMF mismatch 1,087\nrotor inner radius 152 \u00b7 thermal loading 116",
            ha="center", va="center", fontsize=6.5, linespacing=1.45)
    arrow((X[2] + W / 2, Y[1] - g), (X[2] + W / 2, Y[2] + H + g), ls="--", color=ORANGE)   # 6 -> rejected
    fig.savefig(f"{OUT}/Fig1_workflow.png", dpi=DPI, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 2
def fig2():
    d = pd.read_csv("BLDC_Dataset_v3_5000.csv", float_precision="round_trip")
    P = d["Rated Output Power (kW)"]; eta = d["Efficiency (eta) (%)"]
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.7)); axs = axs.ravel()
    ax = axs[0]; ax.hist(P, bins=np.logspace(0, 2, 21), color=TEAL, ec="white", lw=0.4); logticks(ax)
    ax.set_xlabel("Rated power (kW)"); ax.set_ylabel("Designs"); panel(ax, "a")
    ax = axs[1]; ax.hist(d["Rated Speed (Sr) (rpm)"], bins=20, color=TEAL, ec="white", lw=0.4)
    ax.set_xlabel("Rated speed (rpm)"); ax.set_ylabel("Designs"); panel(ax, "b")
    ax = axs[2]
    poles = [2, 4, 6, 8]; n1 = [((d["Num Poles (Nm)"] == p) & (d["Slots/Pole/Phase (Nspp)"] == 1)).sum() for p in poles]
    n2 = [((d["Num Poles (Nm)"] == p) & (d["Slots/Pole/Phase (Nspp)"] == 2)).sum() for p in poles]
    ax.bar(range(4), n1, color=TEAL, label="1 slot/pole/phase"); ax.bar(range(4), n2, bottom=n1, color=ORANGE, label="2 slots/pole/phase")
    ax.set_xticks(range(4)); ax.set_xticklabels(poles); ax.set_xlabel("Number of poles"); ax.set_ylabel("Designs")
    ax.set_ylim(0, 2000); ax.legend(frameon=False, fontsize=6.5, loc="upper left"); panel(ax, "c")
    ax = axs[3]; ax.scatter(P, d["Rated Speed (Sr) (rpm)"], s=2, alpha=0.35, color=TEAL, rasterized=True)
    logticks(ax); ax.set_xlabel("Rated power (kW)"); ax.set_ylabel("Rated speed (rpm)"); panel(ax, "d")
    ax = axs[4]
    pc = {2: "#d95f02", 4: "#1b9e77", 6: "#7570b3", 8: "#e7298a"}
    for p_ in [8, 6, 4, 2]:
        m_ = d["Num Poles (Nm)"] == p_
        ax.scatter(P[m_], eta[m_], s=2, alpha=0.35, color=pc[p_], rasterized=True, label=f"{p_} poles")
    bins = np.logspace(0, 2, 11); mid = np.sqrt(bins[:-1] * bins[1:])
    med = [eta[(P >= a) & (P < b)].median() for a, b in zip(bins[:-1], bins[1:])]
    ax.plot(mid, med, color="black", lw=1.5, label="median"); logticks(ax)
    ax.set_xlabel("Rated power (kW)"); ax.set_ylabel("Efficiency (%)")
    leg = ax.legend(frameon=False, fontsize=6.2, loc="lower right", markerscale=3, handletextpad=0.3, labelspacing=0.25)
    panel(ax, "e")
    ax = axs[5]
    cols = [("Ohmic Loss (Pr) (W)", "Ohmic", TEAL), ("Core Loss (Pcl) (W)", "Core", ORANGE),
            ("Mech Loss (Pmech) (W)", "Mechanical", GREEN), ("Stray Loss (Pstray) (W)", "Stray (assumed)", GREY)]
    for c, lab, col in cols:
        share = d[c] / (P * 1e3) * 100
        ax.plot(mid, [share[(P >= a) & (P < b)].median() for a, b in zip(bins[:-1], bins[1:])], marker="o", ms=3, lw=1.3, color=col, label=lab)
    logticks(ax); ax.set_xlim(1, 100); ax.set_xlabel("Rated power (kW)"); ax.set_ylabel("Median loss, % of output")
    ax.legend(frameon=False, fontsize=6.5); panel(ax, "f")
    fig.tight_layout(); fig.savefig(f"{OUT}/Fig2_dataset_overview.png", dpi=DPI, facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ Figs 3, 4
def heat(df, val, fn, vmin, vmax):
    pv = df.pivot(index="target", columns="model", values=val)[MODELS].loc[TARGETS]
    fig, a = plt.subplots(figsize=(7.0, 2.9))
    im = a.imshow(np.clip(pv.values, vmin, vmax), cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
    a.set_xticks(range(8)); a.set_xticklabels([NAMES[m] for m in MODELS], rotation=30, ha="right"); a.set_yticks(range(6)); a.set_yticklabels(TSHORT)
    for i in range(6):
        for j in range(8):
            v = pv.values[i, j]; a.text(j, i, "<\u221210" if v < -9.995 else f"{v:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=7)
    for s in a.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=a, pad=0.02); cb.set_label("R\u00b2")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fn}", dpi=DPI, facecolor="white"); plt.close(fig)


def fig3_4():
    cv = pd.concat([pd.read_pickle(f) for f in ["o8_CV_0_1.pkl", "o8_CV_2_3.pkl", "o8_CV_4_5.pkl"]])
    heat(cv, "R2_mean", "Fig3_cv_r2_heatmap.png", 0, 1)
    heat(pd.read_pickle("o8_X.pkl"), "R2", "Fig4_power_extrapolation.png", -1, 1)


# ------------------------------------------------------------------ Figs S1, S2
def figS1():
    H = pd.read_pickle("o8_H.pkl"); P = pd.read_pickle("o8_pred_eff.pkl"); yt = P["y_true"]
    lo = min(yt.min(), min(p.min() for p in P["pred"].values())); hi = max(yt.max(), max(p.max() for p in P["pred"].values()))
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.0), sharex=True, sharey=True)
    for a, m in zip(ax.ravel(), MODELS):
        r = H[(H.target == TARGETS[0]) & (H.model == m)].iloc[0]
        a.scatter(yt, P["pred"][m], s=3, alpha=0.35, color=TEAL, rasterized=True); a.plot([lo, hi], [lo, hi], "k--", lw=0.7)
        a.set_title(f"{NAMES[m]}\nR\u00b2 = {r.R2:.3f}, MAE = {r.MAE:.2f} pp", fontsize=7)
    for a in ax[1]: a.set_xlabel("True efficiency (%)")
    for a in ax[:, 0]: a.set_ylabel("Predicted efficiency (%)")
    fig.tight_layout(); fig.savefig(f"{OUT}/FigS1_efficiency_true_vs_predicted.png", dpi=DPI, facecolor="white"); plt.close(fig)


def figS2():
    LC = pd.read_pickle("o8_LC_0.pkl")
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.0), sharey=True)
    for a, m in zip(ax.ravel(), MODELS):
        g = LC[LC.model == m].groupby("n_train")[["R2_train", "R2_val"]].agg(["mean", "std"]); n = g.index.values
        for col, c, lab in [("R2_train", RED, "Training"), ("R2_val", TEAL, "Cross-validation")]:
            a.plot(n, g[(col, "mean")], "o-", ms=2.5, lw=1.1, color=c, label=lab)
            a.fill_between(n, g[(col, "mean")] - g[(col, "std")], g[(col, "mean")] + g[(col, "std")], color=c, alpha=0.15)
        a.set_title(NAMES[m], fontsize=7.5); a.set_ylim(0, 1.03)
    for a in ax[1]: a.set_xlabel("Training designs")
    for a in ax[:, 0]: a.set_ylabel("R\u00b2")
    ax[0, 0].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/FigS2_efficiency_learning_curves.png", dpi=DPI, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3_4(); figS1(); figS2()
    print("figures written to", OUT)
