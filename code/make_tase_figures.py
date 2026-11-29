"""Generate 8 consolidated IEEE T-ASE vector PDF figures from experiment_results.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT_DIR / "results" / "experiment_results.json"
FIG_DIR = ROOT_DIR / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6C757D"
C_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def load_data() -> dict:
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1_architecture(data: dict) -> None:
    """Fig 1: Preserve high-resolution illustrated architecture PDF when present."""
    png_path = FIG_DIR / "fig1_architecture_flow.png"
    pdf_path = FIG_DIR / "fig1_architecture_flow.pdf"
    if png_path.exists() and pdf_path.exists():
        return
    bench = data["exp8_compute"]["measured_cpu"]
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec=C_BLUE, title_c=C_DARK, lw=1.1):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=title_c)
        if body:
            ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=6.7, color=C_DARK, linespacing=1.25)

    def arrow(x1, y1, x2, y2, label="", color=C_DARK, rad=0.0, lx=0.0, ly=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                              linewidth=1.0, color=color, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                    fontsize=6.5, color=color, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # Left: Coupled Glasshouse Simulator / Plant
    box(1.5, 4.0, 24.5, 36.0, "Coupled CEA Glasshouse\n(500 m² Cell)",
        "• IM/DD VLC (450–470 nm)\n  Lambertian + Beer–Lambert\n  + Mie RH + Solar Noise\n"
        "• RF Backup (2.4 GHz)\n• FAO-56 ET & Substrate\n  (Moisture, EC, pH, NPK)\n• Crop Phenology\n  (BBCH, LAI, PAR, Stress)",
        fc="#EEF6FB", ec=C_BLUE, lw=1.2)

    # Top Center: 15-D State + Telemetry
    box(30.0, 29.5, 25.0, 10.5, "15-D Crop–Link State s_t",
        "Climate (T, RH, I_sol, CO₂, θ_m)\nCrop (BBCH, LAI, stress, T_harv)\nSoil (pH, EC, NPK) + Link (AP, RSSI, L_net)",
        fc="#FFFBEB", ec=C_AMBER, lw=1.1)

    # Middle Center: Decentralized Agents
    box(30.0, 11.5, 25.0, 14.5, f"4 Decentralized Agent Q-Nets",
        f"IHC (3) | ETL (3) | ARS (6) | EHM (4)\n"
        f"MLP 15→32→32→|Aᵢ| (CTDE)\n"
        f"Total: {bench['total_params']:,} params ({bench['weights_fp32_kb']:.1f} KB FP32)\n"
        f"Measured CPU p50: {bench['p50_ms']:.3f} ms/cycle",
        fc="#F0FDF4", ec=C_GREEN, lw=1.2)

    # Bottom Center: QMIX Training Only
    box(30.0, 2.0, 25.0, 6.8, "Centralized QMIX Mixer (Train Only)",
        "Monotonic hypernetwork (∂Q_tot/∂Qᵢ ≥ 0)\n+ 3-Stage Curriculum & Reward Shaping",
        fc="#FDF2F8", ec=C_PURPLE, lw=1.0)

    # Right: Hard Safety Action Mask + Actuators
    box(60.5, 21.5, 19.0, 18.5, "Hard Safety Shield",
        "Photoperiod (06–20 h):\n  Enforce D_LED ≥ 55%\n  for PAR ≥ PAR_min\nMoisture Limits:\n  Block surplus/stress\n  irrigation commands",
        fc="#FEF2F2", ec=C_ORANGE, lw=1.2)

    box(82.5, 21.5, 16.0, 18.5, "Actuation & Hybrid\nRadio Links",
        "• Dual-use LEDs\n  (Dimming + VLC)\n• RF Interface\n• Drip/Fertigation\n• Packet Scheduler",
        fc="#F3F4F6", ec=C_GRAY, lw=1.1)

    box(60.5, 3.0, 38.0, 14.0, "Execution Telemetry & Joint Reward (r_t)",
        "• Non-circular 5-term DS_ok: PAR ∧ Comm ∧ Collision ∧ Energy ∧ Crop\n"
        "• Traffic-weighted vs. 24-h Time-weighted VLC Offload + Independent RF Red.\n"
        "• Agronomic Proxies: Harvested Biomass Yield (kg/m²) & WP (kg/m³)",
        fc="#F8FAFC", ec=C_DARK, lw=1.0)

    arrow(26.5, 34.7, 29.6, 34.7, "s_t", C_BLUE)
    arrow(42.5, 29.2, 42.5, 26.5, "oᵢ", C_DARK)
    arrow(42.5, 9.2, 42.5, 11.2, "∇Q", C_PURPLE)
    arrow(55.4, 23.0, 60.1, 29.5, "a_t", C_GREEN)
    arrow(79.9, 30.7, 82.1, 30.7, "a_safe", C_ORANGE)
    arrow(90.5, 21.0, 90.5, 17.5, "", C_GRAY)
    arrow(60.1, 8.0, 26.5, 8.0, "u_t, next state", C_DARK)

    fig.savefig(FIG_DIR / "fig1_architecture_flow.pdf")
    plt.close(fig)


def make_fig2_snr(data: dict) -> None:
    """Fig 2: Channel SNR & coverage vs. LAI + 10 dB crossover."""
    exp1 = data["exp1_channel"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)

    for scen, col, ls_nom, ls_st, label_p in [
        ("orchid", C_BLUE, "-", "--", "Orchid (μ=0.50)"),
        ("tomato", C_ORANGE, "-", "--", "Tomato (μ=0.70)"),
    ]:
        nom = exp1[scen]["nominal_sweep"]
        st = exp1[scen]["stress_sweep"]
        lai = [r["lai"] for r in nom]
        ax1.plot(lai, [r["snr_mean_db"] for r in nom], color=col, ls=ls_nom, lw=1.6, label=f"{label_p} Mean (Nom)")
        ax1.plot(lai, [r["snr_min_db"] for r in nom], color=col, ls=":", lw=1.3, label=f"{label_p} Min (Nom)")
        ax1.plot(lai, [r["snr_mean_db"] for r in st], color=col, ls=ls_st, lw=1.1, alpha=0.75, label=f"{label_p} Mean (Stress)")
        ax2.plot(lai, [r["cov_pct"] for r in nom], color=col, ls=ls_nom, lw=1.6, marker="o", ms=3, label=f"{label_p} Nom")
        ax2.plot(lai, [r["cov_pct"] for r in st], color=col, ls=ls_st, lw=1.2, marker="s", ms=2.8, alpha=0.8, label=f"{label_p} Stress")

    ax1.axhline(10.0, color=C_DARK, ls="-.", lw=1.0, label="10 dB OOK Target")
    cx_o = exp1["orchid"]["crossover_lai_min_snr_nominal"]
    cx_t = exp1["tomato"]["crossover_lai_min_snr_nominal"]
    ax1.annotate(f"Min-SNR < 10 dB\nOrchid LAI={cx_o}\nTomato LAI={cx_t}",
                 xy=(cx_o, 10.0), xytext=(3.7, 3.0),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK),
                 fontsize=6.8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRAY, alpha=0.9))
    ax1.set_title("(a) Mean & Worst-Node VLC SNR vs. Canopy LAI")
    ax1.set_xlabel("Leaf Area Index (LAI, m²/m²)")
    ax1.set_ylabel("Received VLC SNR (dB)")
    ax1.set_ylim(-2, 27)
    ax1.grid(True)
    ax1.legend(loc="lower left", ncol=2, frameon=True, fontsize=6.0)

    ax2.set_title("(b) Spatial VLC Coverage (SNR ≥ 10 dB)")
    ax2.set_xlabel("Leaf Area Index (LAI, m²/m²)")
    ax2.set_ylabel("Covered Nodes (%)")
    ax2.set_ylim(0, 106)
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, fontsize=6.6)

    fig.savefig(FIG_DIR / "fig2_snr_coverage.pdf")
    plt.close(fig)


def make_fig3_baselines(data: dict) -> None:
    """Fig 3: Held-out Orchid performance across all 10 controllers with 95% CIs."""
    d_o = data["exp2_orchid"]
    sig_map = {s["baseline"]: s for s in data["exp2_significance_orchid"]}
    order = ["AgriIMS", "RSSI-Hyst+FAO56", "LAI-Rule+FAO56", "RF-only", "MAPPO", "VDN", "CommNet", "IQL", "VLC-only", "Random"]
    short = ["AgriIMS", "RSSI-Hyst", "LAI-Rule", "RF-only", "MAPPO", "VDN", "CommNet", "IQL", "VLC-only", "Random"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 4.15), sharex=True, constrained_layout=True)
    x = np.arange(len(order))

    ds_m = [d_o[k]["ds_pct"]["mean"] for k in order]
    ds_ci = [d_o[k]["ds_pct"]["ci95"] for k in order]
    colors = [C_GREEN if k == "AgriIMS" else (C_AMBER if k in ("RSSI-Hyst+FAO56", "LAI-Rule+FAO56") else C_BLUE) for k in order]
    bars = ax1.bar(x, ds_m, yerr=ds_ci, capsize=2.5, width=0.62, color=colors, edgecolor=C_DARK, linewidth=0.6)
    for i, k in enumerate(order):
        lbl = f"{ds_m[i]:.1f}%"
        if k in sig_map:
            p = sig_map[k]["p_ds_holm"]
            stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
            lbl += f"\n({stars})"
        ax1.text(x[i], ds_m[i] + ds_ci[i] + 1.2, lbl, ha="center", va="bottom", fontsize=6.3)
    ax1.set_ylabel("Decision Success (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Held-Out Decision Success Rate (Mean ± 95% CI, n=10 Seeds; Holm–Bonferroni vs. AgriIMS)")
    ax1.grid(axis="y")

    w = 0.27
    off_tr = [d_o[k]["offload_traffic_pct"]["mean"] for k in order]
    off_t = [d_o[k]["offload_time_pct"]["mean"] for k in order]
    rf_red = [d_o[k]["rf_reduction_pct"]["mean"] for k in order]
    ax2.bar(x - w, off_tr, width=w, color=C_SKY, edgecolor=C_DARK, lw=0.5, label="VLC Offload (Traffic-wt %)")
    ax2.bar(x, off_t, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="VLC Offload (24-h Time-wt %)")
    ax2.bar(x + w, rf_red, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="RF Airtime Reduction (%)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 108)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, rotation=18, ha="right")
    ax2.set_title("(b) Reconciled Traffic-Weighted vs. Time-Weighted VLC Offload & RF Exposure Reduction")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", ncol=3, frameon=True)

    fig.savefig(FIG_DIR / "fig3_baselines.pdf")
    plt.close(fig)


def make_fig4_convergence_ablation(data: dict) -> None:
    """Fig 4: 3-stage convergence curves + 8-variant ablation bar chart."""
    curves = data["exp4_curves"]
    abl = data["exp4_ablations"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.05, 1.1]}, constrained_layout=True)

    ckpts = sorted(int(k) for k in curves["AgriIMS"].keys())
    for name, col, ls in [
        ("AgriIMS", C_GREEN, "-"),
        ("w/o Curriculum", C_AMBER, "--"),
        ("w/o Reward Shaping", C_PURPLE, ":"),
        ("MAPPO", C_BLUE, "-."),
        ("VDN", C_ORANGE, "-."),
    ]:
        if name not in curves:
            continue
        mu = np.array([curves[name][str(c)]["mean"] for c in ckpts])
        sd = np.array([curves[name][str(c)]["std"] for c in ckpts])
        ax1.plot(ckpts, mu, color=col, ls=ls, lw=1.6, marker="o", ms=2.8, label=name)
        if name in ("AgriIMS", "MAPPO", "VDN"):
            ax1.fill_between(ckpts, mu - sd, mu + sd, color=col, alpha=0.14)

    ax1.axvline(24, color=C_GRAY, ls=":", lw=0.9)
    ax1.axvline(56, color=C_GRAY, ls=":", lw=0.9)
    ax1.text(12, 34, "S1", ha="center", fontsize=6.6, color=C_GRAY)
    ax1.text(40, 34, "S2", ha="center", fontsize=6.6, color=C_GRAY)
    ax1.text(105, 34, "S3 (Full 15-D)", ha="center", fontsize=6.6, color=C_GRAY)
    ax1.set_title("(a) 3-Stage Curriculum Learning Curves")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Held-Out Decision Success (%)")
    ax1.set_ylim(28, 102)
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.2)

    abl_keys = [
        "Full AgriIMS",
        "w/o Curriculum",
        "w/o Soil State",
        "w/o Channel Feat",
        "w/o Crop State",
        "w/o Reward Shaping",
        "VDN (No Mixer)",
        "w/o Action Mask (Eval Unmasked)",
    ]
    abl_lbls = [
        "Full AgriIMS",
        "w/o Curriculum",
        "w/o Soil State",
        "w/o Channel Feat",
        "w/o Crop State",
        "w/o Reward Shaping",
        "VDN (No Mixer)",
        "w/o Safety Mask",
    ]
    y = np.arange(len(abl_keys))[::-1]
    means = [abl[k]["ds_pct"]["mean"] for k in abl_keys]
    stds = [abl[k]["ds_pct"]["std"] for k in abl_keys]
    par_v = [abl[k]["par_viol_pct"]["mean"] for k in abl_keys]
    cols = [C_GREEN if k == "Full AgriIMS" else (C_ORANGE if "Mask" in k else C_BLUE) for k in abl_keys]
    ax2.barh(y, means, xerr=stds, capsize=2.2, height=0.62, color=cols, edgecolor=C_DARK, lw=0.6)
    for yi, m, sd, pv in zip(y, means, stds, par_v):
        extra = f" (PAR viol: {pv:.1f}%)" if pv > 0.5 else ""
        ax2.text(m + sd + 1.0, yi, f"{m:.1f}%{extra}", va="center", ha="left", fontsize=6.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels(abl_lbls)
    ax2.set_xlim(0, 125)
    ax2.set_xlabel("Held-Out Decision Success (%)")
    ax2.set_title("(b) Component & Safety-Mask Ablation (n=10)")
    ax2.grid(axis="x")

    fig.savefig(FIG_DIR / "fig4_convergence_ablation.pdf")
    plt.close(fig)


def make_fig5_agronomic_transfer(data: dict) -> None:
    """Fig 5: Agronomic yield / WP comparison + Orchid -> Tomato transfer."""
    d_o = data["exp2_orchid"]
    d_t = data["exp2_tomato"]
    tr = data["exp5_transfer"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), constrained_layout=True)

    ctrls = ["AgriIMS", "RSSI-Hyst+FAO56", "LAI-Rule+FAO56", "VDN", "MAPPO", "RF-only"]
    lbls = ["AgriIMS", "RSSI-Hyst", "LAI-Rule", "VDN", "MAPPO", "RF-only"]
    x = np.arange(len(ctrls))
    w = 0.35
    # Normalize each crop yield to RF-only baseline (=1.0x) to compare Orchid & Tomato on shared axis
    o_base = d_o["RF-only"]["yield_kg_m2"]["mean"]
    t_base = d_t["RF-only"]["yield_kg_m2"]["mean"]
    o_rel = [d_o[c]["yield_kg_m2"]["mean"] / o_base for c in ctrls]
    t_rel = [d_t[c]["yield_kg_m2"]["mean"] / t_base for c in ctrls]
    ax1.bar(x - w / 2, o_rel, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Orchid (rel. to RF-only)")
    ax1.bar(x + w / 2, t_rel, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Tomato (rel. to RF-only)")
    for xi, ov, tv, c in zip(x, o_rel, t_rel, ctrls):
        ax1.text(xi - w / 2, ov + 0.04, f"{d_o[c]['yield_kg_m2']['mean']:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
        ax1.text(xi + w / 2, tv + 0.04, f"{d_t[c]['yield_kg_m2']['mean']:.1f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.axhline(1.0, color=C_GRAY, ls=":", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, rotation=18, ha="right")
    ax1.set_ylim(0, max(max(o_rel), max(t_rel)) + 0.55)
    ax1.set_ylabel("Yield Multiplier vs. RF-only (x)")
    ax1.set_title("(a) 90-Day Seasonal Yield Proxy (kg/m² annotated)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True)

    t_keys = ["Zero-shot (Orchid->Tomato)", "20-ep Fine-tune", "Tomato Scratch (160 ep)", "Tomato RSSI-Hyst+FAO56"]
    t_lbls = ["Zero-Shot\n(0 ep)", "Fine-Tune\n(20 ep)", "Scratch\n(160 ep)", "RSSI-Hyst\n+FAO56"]
    xt = np.arange(len(t_keys))
    ds_t = [tr[k]["ds_pct"]["mean"] for k in t_keys]
    ds_sd = [tr[k]["ds_pct"]["std"] for k in t_keys]
    wp_t = [tr[k]["water_prod_kg_m3"]["mean"] for k in t_keys]
    ax2_r = ax2.twinx()
    b1 = ax2.bar(xt - 0.17, ds_t, yerr=ds_sd, capsize=2.2, width=0.32, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label="Decision Success (%)")
    b2 = ax2_r.bar(xt + 0.17, wp_t, width=0.32, color=C_SKY, edgecolor=C_DARK, lw=0.5, label="Water Prod. (kg/m³)")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_lbls)
    ax2.set_ylabel("Decision Success (%)")
    ax2_r.set_ylabel("Water Productivity (kg/m³)")
    ax2.set_ylim(0, 112)
    ax2_r.set_ylim(0, max(wp_t) * 1.28)
    for xi, dval, wval in zip(xt, ds_t, wp_t):
        ax2.text(xi - 0.17, dval + 2.5, f"{dval:.1f}", ha="center", va="bottom", fontsize=6.0)
        ax2_r.text(xi + 0.17, wval + max(wp_t) * 0.03, f"{wval:.0f}", ha="center", va="bottom", fontsize=6.0)
    ax2.set_title("(b) Cross-Crop Transfer (Orchid → Tomato)")
    ax2.grid(axis="y")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=6.1)

    fig.savefig(FIG_DIR / "fig5_agronomic_transfer.pdf")
    plt.close(fig)


def make_fig6_diurnal(data: dict) -> None:
    """Fig 6: 24-hour diurnal offload & end-to-end latency profiles."""
    di = data["exp6_diurnal"]
    d_o = data["exp2_orchid"]
    hours = np.arange(24)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 3.85), sharex=True, constrained_layout=True)

    for ax in (ax1, ax2):
        ax.axvspan(20, 22, color=C_AMBER, alpha=0.10)
        ax.axvspan(22, 23.5, color=C_GRAY, alpha=0.14)
        ax.axvspan(0, 6, color=C_GRAY, alpha=0.14)

    styles = [
        ("AgriIMS", C_GREEN, "-", "o"),
        ("RSSI-Hyst+FAO56", C_AMBER, "--", "s"),
        ("MAPPO", C_BLUE, "-.", "^"),
        ("RF-only", C_GRAY, ":", "d"),
    ]
    for name, col, ls, mk in styles:
        off = np.array(di[name]["offload_mean_pct"])
        off_sd = np.array(di[name]["offload_std_pct"])
        lat = np.array(di[name]["latency_mean_ms"])
        lbl = name
        if name == "AgriIMS":
            lbl = f"AgriIMS (Time: {d_o[name]['offload_time_pct']['mean']:.1f}%, Traffic: {d_o[name]['offload_traffic_pct']['mean']:.1f}%)"
        ax1.plot(hours, off, color=col, ls=ls, marker=mk, ms=2.8, lw=1.5, label=lbl)
        if name == "AgriIMS":
            ax1.fill_between(hours, np.clip(off - off_sd, 0, 100), np.clip(off + off_sd, 0, 100), color=col, alpha=0.15)
        ax2.plot(hours, lat, color=col, ls=ls, marker=mk, ms=2.8, lw=1.5, label=name)

    ax1.text(13, 18, "Full Photoperiod (06:00–20:00)", fontsize=6.6, color=C_DARK, ha="center")
    ax1.text(2.8, 86, "Dark\n(RF)", fontsize=6.4, color=C_GRAY, ha="center")
    ax1.text(21, 86, "Dim", fontsize=6.4, color=C_AMBER, ha="center")
    ax1.set_ylabel("Hourly VLC Offload (%)")
    ax1.set_ylim(-4, 108)
    ax1.set_title("(a) 24-Hour VLC Offload Profile & Reconciled Traffic vs. Time Averages")
    ax1.grid(True)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.25, 0.02), frameon=True, fontsize=6.2)

    ax2.set_ylabel("Mean Latency (ms)")
    ax2.set_xlabel("Hour of Day (h)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_title("(b) Diurnal End-to-End Packet Latency")
    ax2.grid(True)
    ax2.legend(loc="upper right", ncol=4, frameon=True, fontsize=6.2)

    fig.savefig(FIG_DIR / "fig6_diurnal.pdf")
    plt.close(fig)


def make_fig7_sensitivity_pareto(data: dict) -> None:
    """Fig 7: Density scaling, reward-weight alpha Pareto & optical perturbation resilience."""
    dens_a = data["exp7_density"]["agriims"]
    dens_h = data["exp7_density"]["rssi_hyst"]
    alpha_d = data["exp7_alpha"]
    pert = data["exp7_perturbations"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.65), constrained_layout=True)

    # Panel A: Fixture/Node density
    d_keys = ["12f_24n", "16f_32n", "24f_48n", "32f_64n", "40f_80n"]
    d_lbls = ["12/24", "16/32", "24/48", "32/64", "40/80"]
    xd = np.arange(len(d_keys))
    ya = [dens_a[k]["ds_pct"]["mean"] for k in d_keys]
    ya_sd = [dens_a[k]["ds_pct"]["std"] for k in d_keys]
    yh = [dens_h[k]["ds_pct"]["mean"] for k in d_keys]
    ax1.errorbar(xd, ya, yerr=ya_sd, capsize=2.5, color=C_GREEN, marker="o", ms=3.5, lw=1.5, label="AgriIMS")
    ax1.plot(xd, yh, color=C_AMBER, marker="s", ms=3.2, ls="--", lw=1.3, label="RSSI-Hyst+FAO56")
    ax1.set_xticks(xd)
    ax1.set_xticklabels(d_lbls, rotation=20)
    ax1.set_xlabel("Luminaires / Sensor Nodes")
    ax1.set_ylabel("Decision Success (%)")
    ax1.set_ylim(75, 100)
    ax1.set_title("(a) Spatial Density Scaling")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.0)

    # Panel B: Alpha weight Pareto (Yield vs. Traffic Offload, bubble color = DS)
    a_keys = ["0.7_0.2_0.1", "0.5_0.2_0.3", "0.2_0.7_0.1", "0.2_0.2_0.6", "0.33_0.34_0.33"]
    a_lbls = ["(0.7,0.2,0.1)", "(0.5,0.2,0.3)", "(0.2,0.7,0.1)", "(0.2,0.2,0.6)", "Balanced*"]
    offs = [alpha_d[k]["offload_traffic_pct"]["mean"] for k in a_keys]
    ylds = [alpha_d[k]["yield_kg_m2"]["mean"] for k in a_keys]
    dss = [alpha_d[k]["ds_pct"]["mean"] for k in a_keys]
    sc = ax2.scatter(offs, ylds, c=dss, cmap="viridis", s=55, edgecolors=C_DARK, lw=0.7, vmin=78, vmax=96)
    for ox, oy, lb in zip(offs, ylds, a_lbls):
        ax2.annotate(lb, (ox, oy), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=5.6)
    ax2.set_xlabel("Traffic Offload (%)")
    ax2.set_ylabel("Orchid Yield (kg/m²)")
    ax2.set_title("(b) Reward w Pareto")
    ax2.grid(True)
    cb = fig.colorbar(sc, ax=ax2, pad=0.02, aspect=18)
    cb.set_label("DS (%)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)

    # Panel C: Perturbation Resilience
    p_modes = ["nominal", "solar_spike", "dust_4p5db"]
    p_lbls = ["Nominal", "Solar\nSpike", "Dust\n+4.5 dB"]
    xp = np.arange(len(p_modes))
    w = 0.25
    for idx, (ctrl, col) in enumerate([("AgriIMS", C_GREEN), ("RSSI-Hyst+FAO56", C_AMBER), ("VLC-only", C_ORANGE)]):
        vals = [pert[ctrl][m]["ds_pct"]["mean"] for m in p_modes]
        ax3.bar(xp + (idx - 1) * w, vals, width=w, color=col, edgecolor=C_DARK, lw=0.5, label=ctrl.split("+")[0])
    ax3.set_xticks(xp)
    ax3.set_xticklabels(p_lbls)
    ax3.set_ylabel("Decision Success (%)")
    ax3.set_ylim(0, 105)
    ax3.set_title("(c) Optical Perturbations")
    ax3.grid(axis="y")
    ax3.legend(loc="lower left", frameon=True, fontsize=5.8)

    fig.savefig(FIG_DIR / "fig7_sensitivity_pareto.pdf")
    plt.close(fig)


def make_fig8_compute(data: dict) -> None:
    """Fig 8: Measured CPU inference benchmark, multi-cell scaling & datasheet projections."""
    comp = data["exp8_compute"]
    bench = comp["measured_cpu"]
    cells = comp["cell_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), constrained_layout=True)

    # Panel A: Multi-cell measured CPU latency
    nc = [c["n_cells"] for c in cells]
    ms = [c["measured_cpu_cycle_ms"] for c in cells]
    ax1.plot(nc, ms, color=C_BLUE, marker="o", ms=4.5, lw=1.8, label="Measured CPU Forward Pass")
    for x, y in zip(nc, ms):
        ax1.annotate(f"{y:.3f} ms\n({x*500} m²)", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.0)
    ax1.set_xticks(nc)
    ax1.set_xlabel("Glasshouse Cells (×500 m²)")
    ax1.set_ylabel("Control-Cycle Inference (ms)")
    ax1.set_ylim(0, max(ms) * 1.45)
    ax1.set_title(f"(a) Measured CPU Scaling ({bench['total_params']:,} Params, {bench['flops_per_cycle']:,} FLOPs)")
    ax1.grid(True)

    # Panel B: Percentile bars (Measured CPU) + RAM footprint comparison across Edge SKUs
    pct_lbls = ["p50\n(Meas.)", "p95\n(Meas.)", "p99\n(Meas.)", "Mean\n(Meas.)"]
    pct_vals = [bench["p50_ms"], bench["p95_ms"], bench["p99_ms"], bench["mean_ms"]]
    xp = np.arange(len(pct_lbls))
    ax2.bar(xp, pct_vals, width=0.52, color=[C_GREEN, C_BLUE, C_ORANGE, C_SKY], edgecolor=C_DARK, lw=0.6)
    for i, v in enumerate(pct_vals):
        ax2.text(i, v + max(pct_vals) * 0.03, f"{v:.3f} ms", ha="center", va="bottom", fontsize=6.3)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(pct_lbls)
    ax2.set_ylabel("1-Cell Latency (ms, n=10,000)")
    ax2.set_ylim(0, max(pct_vals) * 1.28)
    ax2.set_title("(b) Single-Thread CPU Tail Latency (Control Interval = 3,600 s)")
    ax2.grid(axis="y")
    ax2.text(0.98, 0.92,
             f"Weights: {bench['weights_fp32_kb']:.1f} KB FP32\n"
             f"Est. RSS: 8.4 MB (4 agents)\n"
             f"Orin Nano 8GB / AGX Orin 32GB:\n"
             f"<0.001% of 3,600 s step (proj.)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=C_AMBER, alpha=0.92))

    fig.savefig(FIG_DIR / "fig8_compute_scalability.pdf")
    plt.close(fig)


def main() -> None:
    data = load_data()
    make_fig1_architecture(data)
    make_fig2_snr(data)
    make_fig3_baselines(data)
    make_fig4_convergence_ablation(data)
    make_fig5_agronomic_transfer(data)
    make_fig6_diurnal(data)
    make_fig7_sensitivity_pareto(data)
    make_fig8_compute(data)
    pdfs = sorted(FIG_DIR.glob("*.pdf"))
    print(f"Generated {len(pdfs)} PDF figures in {FIG_DIR}:")
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
