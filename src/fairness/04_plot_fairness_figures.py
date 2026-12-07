"""04_plot_fairness_figures.py

Generate unified Chinese科研 figures (fig13..fig15) for the fairness optimization
and disease-spectrum confounding phase, matching the visual style of fig01..fig12.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
TAB_DIR = ROOT / "outputs" / "fairness" / "tables"
FIG_DIR = ROOT / "outputs" / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["xtick.labelsize"] = 9.0
plt.rcParams["ytick.labelsize"] = 9.0
plt.rcParams["legend.fontsize"] = 8.4

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#5C6670"


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.28, color="#8C96A0")
        ax.set_axisbelow(True)


def save_fig(fig, name: str):
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved: {out.relative_to(ROOT)}")


def fig13_spectrum_confounding():
    sp = json.loads((TAB_DIR / "fair_spectrum_results.json").read_text(encoding="utf-8"))["spectrum"]
    pad_sp = sp["pad_spectrum"]["models"]
    ddi_sp = sp["ddi_spectrum"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"wspace": 0.28})

    # Left: PAD raw vs NEV/SEK-standardized Delta Spec
    p_models = ["M1", "M2", "M4a", "M4b"]
    p_lbls = ["M1\n基础颜色", "M2\n颜色+对比度", "M4a\nResNet50", "M4b\nViT-B/16"]
    x1 = np.arange(len(p_models))
    w = 0.34
    raw_g = [pad_sp[m]["raw_dspec"] for m in p_models]
    adj_g = [pad_sp[m]["std_dspec"] for m in p_models]
    ax1.axhline(0, color=DARK, linestyle="--", lw=1.1)
    b1 = ax1.bar(x1 - w / 2, raw_g, w, label="原始年龄特异度差 ΔSpec", color=BLUE, alpha=0.88)
    b2 = ax1.bar(x1 + w / 2, adj_g, w, label="按 NEV/SEK 病谱直接标化后 ΔSpec", color=RED, alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v - 0.015 if v < 0 else v + 0.008,
                     f"{v:+.3f}", ha="center", va="top" if v < 0 else "bottom", fontsize=8.2, color=DARK)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(p_lbls)
    ax1.set_ylim(-0.24, 0.06)
    ax1.set_ylabel("特异度差值 ΔSpec (>=65 岁 − <50 岁)")
    ax1.set_title("PAD 良性病谱 (NEV/SEK) 直接标化前后对比")
    clean_ax(ax1)
    ax1.legend(loc="lower left", frameon=True)

    # Right: DDI all vs shared 8 malignant diseases vs excl. MF
    d_models = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
    x2 = np.arange(len(d_models))
    w2 = 0.25
    g_all = [ddi_sp[m]["all_dsens"] for m in d_models]
    g_sh = [ddi_sp[m]["shared_dsens"] for m in d_models]
    g_nomf = [ddi_sp[m]["shared_nomf_dsens"] for m in d_models]
    ax2.axhline(0, color=DARK, linestyle="--", lw=1.1)
    ax2.bar(x2 - w2, g_all, w2, label="全样本 (166 例恶性)", color=BLUE, alpha=0.88)
    ax2.bar(x2, g_sh, w2, label="共有 8 种恶性病 (76 例)", color=ORANGE, alpha=0.88)
    ax2.bar(x2 + w2, g_nomf, w2, label="共有病种去蕈样肉芽肿 (47 例)", color=GREEN, alpha=0.88)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(d_models)
    ax2.set_ylim(-0.44, 0.14)
    ax2.set_ylabel("敏感度落差 ΔSens (FST V-VI − FST I-II)")
    ax2.set_title("DDI 共有恶性病种分层对 ΔSens 的影响")
    clean_ax(ax2)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    save_fig(fig, "fig13_spectrum_confounding.png")


def fig14_fairness_training_tradeoff():
    ft = json.loads((TAB_DIR / "fair_training_results.json").read_text(encoding="utf-8"))
    methods = ["A0_ERM", "A1_Reweight", "A2_GroupDRO", "A3_GapPenalty"]
    m_lbls = ["A0 ERM\n(基线)", "A1 联合\n再加权", "A2 Group\nDRO", "A3 可微\n公平惩罚"]
    m_cols = [GRAY, SKY, ORANGE, GREEN]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"wspace": 0.30})

    # Left: DDI (M2 & M4a) - Worst-group Sensitivity vs Overall AUC
    ddi_m = ft["ddi"]["models"]
    ax1 = axes[0]
    ddi_offs = {
        "M2_A0_ERM": (6, -5), "M2_A1_Reweight": (6, 4), "M2_A2_GroupDRO": (6, 4), "M2_A3_GapPenalty": (6, 5),
        "M4a_A0_ERM": (7, 4), "M4a_A1_Reweight": (7, -7), "M4a_A2_GroupDRO": (-50, 4), "M4a_A3_GapPenalty": (-52, -4),
    }
    for feat, marker in [("M2", "s"), ("M4a", "o")]:
        xs, ys = [], []
        for meth, mlbl, col in zip(methods, m_lbls, m_cols):
            k = f"{feat}_{meth}"
            auc = ddi_m[k]["overall"]["auc"]["point"]
            wst = ddi_m[k]["worst"]["point"]
            xs.append(auc)
            ys.append(wst)
            ax1.scatter(auc, wst, s=110, color=col, marker=marker, edgecolor=DARK, lw=0.9,
                        label=mlbl.replace("\n", " ") if feat == "M4a" else None, zorder=3)
            ax1.annotate(f"{feat}-{meth.split('_')[0]}", (auc, wst),
                         textcoords="offset points", xytext=ddi_offs[k], fontsize=8.0, color=DARK)
        ax1.plot(xs, ys, linestyle=":", color="#AAAAAA", lw=1.0, zorder=1)
    ax1.set_xlim(0.515, 0.778)
    ax1.set_xlabel("整体 ROC-AUC (越大越好)")
    ax1.set_ylabel("最差肤色组敏感度 Worst-Group Sens")
    ax1.set_title("DDI 公平性训练权衡：整体 AUC vs 最差组敏感度\n(方形=M2，圆形=M4a)")
    clean_ax(ax1, grid_axis="both")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Right: PAD (M4a & M4b) - Worst-group Specificity vs Overall AUC
    pad_m = ft["pad"]["models"]
    ax2 = axes[1]
    pad_offs = {
        "M4a_A0_ERM": (7, 3), "M4a_A1_Reweight": (-48, 4), "M4a_A2_GroupDRO": (7, -6), "M4a_A3_GapPenalty": (7, 4),
        "M4b_A0_ERM": (7, 3), "M4b_A1_Reweight": (7, -3), "M4b_A2_GroupDRO": (7, 2), "M4b_A3_GapPenalty": (7, 3),
    }
    for feat, marker in [("M4a", "o"), ("M4b", "^")]:
        xs, ys = [], []
        for meth, mlbl, col in zip(methods, m_lbls, m_cols):
            k = f"{feat}_{meth}"
            auc = pad_m[k]["overall"]["auc"]["point"]
            wst = pad_m[k]["worst"]["point"]
            xs.append(auc)
            ys.append(wst)
            clean_lbl = mlbl.replace("\n", " ").replace("(", "").replace(")", "")
            ax2.scatter(auc, wst, s=110, color=col, marker=marker, edgecolor=DARK, lw=0.9,
                        label=clean_lbl if feat == "M4a" else None, zorder=3)
            ax2.annotate(f"{feat}-{meth.split('_')[0]}", (auc, wst),
                         textcoords="offset points", xytext=pad_offs[k], fontsize=8.0, color=DARK)
        ax2.plot(xs, ys, linestyle=":", color="#AAAAAA", lw=1.0, zorder=1)
    ax2.set_xlim(0.905, 0.968)
    ax2.set_xlabel("整体 ROC-AUC (越大越好)")
    ax2.set_ylabel("最差年龄组特异度 Worst-Group Spec")
    ax2.set_title("PAD 公平性训练权衡：整体 AUC vs 最差组特异度\n(圆形=M4a，三角=M4b)")
    clean_ax(ax2, grid_axis="both")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    save_fig(fig, "fig14_fairness_training_tradeoff.png")


def fig15_demographic_and_fusion():
    ff = json.loads((TAB_DIR / "fair_fusion_results.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"wspace": 0.28})

    # Left: Demographic-aware arms (Overall AUC & Worst-group)
    ddi_d = ff["ddi_demo"]["models"]
    pad_d = ff["pad_demo"]["models"]
    arms_lbl = ["纯人口学\n(捷径审计)", "纯图像\n(D0 基线)", "图像+真实\n人口学 (D2)", "图像+交叉\n交互 (D4)"]
    ddi_keys = ["D1_DemoOnly", "D0_ImageOnly", "D2_ImagePlusTrueFST", "D4_PCAInteraction"]
    pad_keys = ["D1_AgeOnly", "M4a_D0_ImageOnly", "M4a_D2_ImagePlusAge", "M4a_D4_PCAInteraction"]
    x = np.arange(len(arms_lbl))
    w = 0.34
    ddi_aucs = [ddi_d[k]["overall"]["auc"]["point"] for k in ddi_keys]
    pad_aucs = [pad_d[k]["overall"]["auc"]["point"] for k in pad_keys]
    b1 = ax1.bar(x - w / 2, ddi_aucs, w, label="DDI (M4a + 肤色)", color=BLUE, alpha=0.88)
    b2 = ax1.bar(x + w / 2, pad_aucs, w, label="PAD (M4a + 年龄)", color=ORANGE, alpha=0.88)
    # Add D3_AutoFST marker on DDI
    d3_auc = ddi_d["D3_ImagePlusAutoFST"]["overall"]["auc"]["point"]
    ax1.scatter([2 - w / 2], [d3_auc], color=RED, marker="D", s=65, zorder=5,
                label=f"DDI D3 自动肤色融合 ({d3_auc:.3f})")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8.0, color=DARK)
    ax1.axhline(0.50, color="#999999", linestyle=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms_lbl)
    ax1.set_ylim(0.42, 1.12)
    ax1.set_ylabel("整体 ROC-AUC")
    ax1.set_title("人口学捷径审计与显式融合对整体 AUC 的影响")
    clean_ax(ax1)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.text(2.48, 1.03, "PAD 加年龄后 ΔSpec 由 -0.155 恶化至\n-0.252 / -0.266 (p<=0.003)",
             ha="center", va="center", fontsize=7.8, color=RED,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor=RED, lw=0.9))

    # Right: Traditional (M2) + Deep (M4a/M4b) feature fusion vs Pure Deep
    ddi_f = ff["ddi_fusion"]["models"]
    pad_f = ff["pad_fusion"]["models"]
    cats = ["DDI\nResNet50", "DDI\nViT-B/16", "PAD\nResNet50", "PAD\nViT-B/16"]
    pure_vals = [ddi_f["M4a"]["overall"]["auc"]["point"], ddi_f["M4b"]["overall"]["auc"]["point"],
                 pad_f["M4a"]["overall"]["auc"]["point"], pad_f["M4b"]["overall"]["auc"]["point"]]
    fus_vals = [ddi_f["M2+M4a"]["overall"]["auc"]["point"], ddi_f["M2+M4b"]["overall"]["auc"]["point"],
                pad_f["M2+M4a"]["overall"]["auc"]["point"], pad_f["M2+M4b"]["overall"]["auc"]["point"]]
    x2 = np.arange(len(cats))
    b3 = ax2.bar(x2 - w / 2, pure_vals, w, label="纯深度特征 (M4a / M4b)", color=BLUE, alpha=0.88)
    b4 = ax2.bar(x2 + w / 2, fus_vals, w, label="传统颜色对比度 + 深度融合 (M2+M4)", color=GREEN, alpha=0.88)
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.010, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8.0, color=DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.55, 1.06)
    ax2.annotate("ΔSpec: -0.155 -> -0.058\n(p=0.012, Worst +0.059)",
                 xy=(2 + w / 2, 0.942), xytext=(1.55, 0.995),
                 ha="center", fontsize=7.8, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax2.set_ylabel("整体 ROC-AUC")
    ax2.set_title("传统手工特征 (M2) 与深度特征融合消融对比")
    clean_ax(ax2)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

    save_fig(fig, "fig15_demographic_and_fusion.png")


def main() -> int:
    print("Building Phase-2 fairness optimization figures...")
    fig13_spectrum_confounding()
    fig14_fairness_training_tradeoff()
    fig15_demographic_and_fusion()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
