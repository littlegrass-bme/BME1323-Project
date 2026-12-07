"""build_report_figures.py

Generate unified, publication-quality Chinese figures for the BME1323
combined research report (DDI skin-tone fairness + PAD-UFES-20 age fairness).

All figures use:
- Unified Okabe-Ito colorblind-safe palette
- Unified Chinese font (Microsoft YaHei / SimHei + DejaVu Sans)
- Unified model naming (M1..M4b)
- 300 DPI PNG saved to outputs/report_figures/
- Exact numbers loaded from frozen DDI tables/JSON and locked PAD outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import roc_curve

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
DDI_IMG_DIR = ROOT / "ddi_data" / "Files_files"
PAD_IMG_DIR = ROOT / "cache" / "padufes" / "images"
DDI_TAB = ROOT / "outputs" / "ddi" / "tables"
DDI_PRED = ROOT / "outputs" / "ddi" / "predictions"
PAD_TAB = ROOT / "outputs" / "pad" / "tables"
PAD_PRED = ROOT / "outputs" / "pad" / "predictions"
FIG_DIR = ROOT / "outputs" / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Unified visual style
# --------------------------------------------------------------------------- #
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["xtick.labelsize"] = 9.5
plt.rcParams["ytick.labelsize"] = 9.5
plt.rcParams["legend.fontsize"] = 9

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#5C6670"
LIGHT_BG = "#F6F8FA"
BORDER = "#D0D7DE"

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
MODEL_LABELS = {
    "M1": "M1\n基础颜色",
    "M2": "M2\n颜色+对比度",
    "M3a": "M3a\n随机森林",
    "M3b": "M3b\nRBF-SVM",
    "M4a": "M4a\nResNet50",
    "M4b": "M4b\nViT-B/16",
}
MODEL_SHORT = {
    "M1": "M1 基础颜色",
    "M2": "M2 颜色+对比度",
    "M3a": "M3a 随机森林",
    "M3b": "M3b RBF-SVM",
    "M4a": "M4a ResNet50",
    "M4b": "M4b ViT-B/16",
}
MODEL_COLORS = {
    "M1": "#4D5656",
    "M2": "#A6ACAF",
    "M3a": ORANGE,
    "M3b": PURPLE,
    "M4a": BLUE,
    "M4b": GREEN,
}
MODEL_LINESTYLES = {
    "M1": "--",
    "M2": "-",
    "M3a": "-",
    "M3b": "-.",
    "M4a": "-",
    "M4b": "-",
}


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


def add_box(ax, x, y, w, h, text, fc=LIGHT_BG, ec=BLUE, lw=1.4, fontsize=9.2,
            text_color=DARK, bold=False, subtext=None):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes
    )
    ax.add_patch(box)
    if subtext:
        ax.text(x + w / 2, y + h * 0.64, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal",
                color=text_color, transform=ax.transAxes)
        ax.text(x + w / 2, y + h * 0.28, subtext, ha="center", va="center",
                fontsize=fontsize - 1.1, color=GRAY, transform=ax.transAxes)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal",
                color=text_color, transform=ax.transAxes)


def arrow(ax, x1, y1, x2, y2, color=GRAY):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1), xycoords=ax.transAxes, textcoords=ax.transAxes,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2)
    )


# --------------------------------------------------------------------------- #
# Fig 01: Project Roadmap & Current Status
# --------------------------------------------------------------------------- #
def fig01_project_roadmap(pad_done: bool):
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.5, 0.94, "BME1323 课程研究项目路线图与当前进度",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=DARK)

    # Track 1: DDI
    ax.text(0.015, 0.77, "主线 A\nDDI 肤色公平性", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=BLUE)
    ddi_nodes = [
        (0.18, "数据审计与去重", "656 -> 651 图\n166 例恶性 (已冻结)", "#EBF5FB", BLUE),
        (0.385, "六模型嵌套 CV", "5×4 分层折\n80% 特异度标定", "#EBF5FB", BLUE),
        (0.59, "组间与配对推断", "Holm 校正完成\nM1/M3a 显著落差", "#EBF5FB", BLUE),
        (0.795, "多阈值与预处理", "P0-P3 阴性结果\n锁定 P0 基线", "#E8F8F5", GREEN),
    ]
    for i, (x, t1, t2, fc, ec) in enumerate(ddi_nodes):
        add_box(ax, x, 0.66, 0.17, 0.21, t1, fc=fc, ec=ec, bold=True, subtext=t2, fontsize=9.2)
        if i < len(ddi_nodes) - 1:
            arrow(ax, x + 0.172, 0.765, ddi_nodes[i + 1][0] - 0.004, 0.765, color=BLUE)

    # Track 2: PAD
    ax.text(0.015, 0.45, "主线 B\nPAD 年龄公平性", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=ORANGE)
    pad_fc = "#E8F8F5" if pad_done else "#FEF5E7"
    pad_ec = GREEN if pad_done else ORANGE
    pad_nodes = [
        (0.18, "数据集筛选与锁定", "DermaCon 淘汰\nPAD 1236 病变锁定", "#EBF5FB", BLUE),
        (0.385, "GPU 特征与嵌套 CV", "1546 图 -> 1236 病变\n" + ("已完成 (已冻结)" if pad_done else "进行中"), pad_fc, pad_ec),
        (0.59, "患者聚类统计检验", "3 年龄组 + Holm 校正\n" + ("已完成 (已冻结)" if pad_done else "待运行"), pad_fc, pad_ec),
        (0.795, "多工作点稳健性", "Spec/Sens/Acc/Youden\n" + ("已完成 (已冻结)" if pad_done else "待运行"), pad_fc, pad_ec),
    ]
    for i, (x, t1, t2, fc, ec) in enumerate(pad_nodes):
        add_box(ax, x, 0.34, 0.17, 0.21, t1, fc=fc, ec=ec, bold=True, subtext=t2, fontsize=9.2)
        if i < len(pad_nodes) - 1:
            arrow(ax, x + 0.172, 0.445, pad_nodes[i + 1][0] - 0.004, 0.445, color=pad_ec)

    # Track 3: Course deliverables
    ax.text(0.015, 0.14, "课程交付节点", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=DARK)
    deliv = [
        (0.18, "中文图文研究报告", "HTML + Markdown\n当前交付", "#E8F8F5", GREEN, 0.17),
        (0.385, "12 月 14 日 Proposal", "英文 <= 4 页 (10%)\n下一阶段撰写", "#FEF5E7", ORANGE, 0.17),
        (0.59, "12 月 30 日课堂汇报", "英文 PPT 8 分钟 (50%)\n核心对比展示", "#F4F6F7", GRAY, 0.17),
        (0.795, "1 月 9 日期末论文", "英文会议格式 (40%)\n代码与结果归档", "#F4F6F7", GRAY, 0.17),
    ]
    for i, (x, t1, t2, fc, ec, w) in enumerate(deliv):
        add_box(ax, x, 0.04, w, 0.19, t1, fc=fc, ec=ec, bold=True, subtext=t2, fontsize=8.8)
        if i < len(deliv) - 1:
            arrow(ax, x + w + 0.004, 0.135, deliv[i + 1][0] - 0.004, 0.135, color=GRAY)

    save_fig(fig, "fig01_project_roadmap.png")


# --------------------------------------------------------------------------- #
# Fig 02: Real Lesion Sample Images (DDI + PAD, no patient IDs)
# --------------------------------------------------------------------------- #
def fig02_dataset_samples():
    ddi_samples = [
        ("000314.png", "FST I-II | 良性\n皮赘 (Acrochordon)", GREEN),
        ("000290.png", "FST I-II | 恶性\n基底细胞癌 (BCC)", RED),
        ("000604.png", "FST III-IV | 良性\n脓肿 (Abscess)", GREEN),
        ("000648.png", "FST III-IV | 恶性\n基底细胞癌 (BCC)", RED),
        ("000067.png", "FST V-VI | 良性\n物理擦伤/溃疡", GREEN),
        ("000162.png", "FST V-VI | 恶性\n黑色素瘤 (Melanoma)", RED),
    ]
    pad_samples = [
        ("PAT_1516_1765_530.png", "<50 岁 | 良性\n色素痣 (NEV)", GREEN),
        ("PAT_967_1827_247.png", "<50 岁 | 恶性\n基底细胞癌 (BCC)", RED),
        ("PAT_1549_1882_230.png", "50-64 岁 | 良性\n脂溢性角化 (SEK)", GREEN),
        ("PAT_46_881_939.png", "50-64 岁 | 恶性\n基底细胞癌 (BCC)", RED),
        ("PAT_1783_3414_120.png", ">=65 岁 | 良性\n脂溢性角化 (SEK)", GREEN),
        ("PAT_684_1302_588.png", ">=65 岁 | 恶性\n基底细胞癌 (BCC)", RED),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(13.6, 5.8), gridspec_kw={"hspace": 0.56, "wspace": 0.14})
    fig.suptitle("两个数据集的真实皮肤病变临床图像示例（无患者标识）",
                 fontsize=13, fontweight="bold", y=0.99, color=DARK)

    for row_idx, (row_title, items, base_dir) in enumerate([
        ("DDI 数据集（按 Fitzpatrick 肤色分组）", ddi_samples, DDI_IMG_DIR),
        ("PAD-UFES-20 数据集（按就诊年龄分组）", pad_samples, PAD_IMG_DIR),
    ]):
        for col_idx, (fname, caption, color) in enumerate(items):
            ax = axes[row_idx, col_idx]
            with Image.open(base_dir / fname) as im:
                im_rgb = ImageOps.fit(im.convert("RGB"), (256, 256), method=Image.Resampling.BICUBIC)
                ax.imshow(im_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(color)
                sp.set_linewidth(2.0)
            ax.set_xlabel(caption, fontsize=8.5, color=DARK, labelpad=4)
            if col_idx == 0:
                ax.set_title(row_title, loc="left", fontsize=10.2, fontweight="bold",
                             color=BLUE if row_idx == 0 else ORANGE, pad=8)

    save_fig(fig, "fig02_dataset_samples.png")


# --------------------------------------------------------------------------- #
# Fig 03: Cohort Distribution & Key Confounding Structure
# --------------------------------------------------------------------------- #
def fig03_cohort_distribution():
    man = pd.read_csv(DDI_PRED / "inclusion_manifest.csv")
    man = man[man["included"].astype(str).str.lower().isin(["true", "1"])].copy()
    man["malignant"] = man["malignant"].astype(str).str.lower().isin(["true", "1"])

    pad_age = pd.read_csv(DDI_TAB / "PAD_Table24_Age_Groups_Locked.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"wspace": 0.28})

    # Left: DDI by skin tone
    tones = [12, 34, 56]
    tone_names = ["FST I-II\n(浅肤色)", "FST III-IV\n(中间肤色)", "FST V-VI\n(深肤色)"]
    ben_ddi = [int(((man["skin_tone"] == t) & (~man["malignant"])).sum()) for t in tones]
    mal_ddi = [int(((man["skin_tone"] == t) & (man["malignant"])).sum()) for t in tones]
    x = np.arange(3)
    w = 0.52
    ax1.bar(x, ben_ddi, w, label="良性 (Benign)", color=SKY, edgecolor="white")
    ax1.bar(x, mal_ddi, w, bottom=ben_ddi, label="恶性 (Malignant)", color=RED, edgecolor="white")
    for i, (b, m) in enumerate(zip(ben_ddi, mal_ddi)):
        tot = b + m
        ax1.text(i, tot + 6, f"总计 {tot}\n恶性 {m} ({100*m/tot:.1f}%)",
                 ha="center", va="bottom", fontsize=8.8, color=DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tone_names)
    ax1.set_ylim(0, 295)
    ax1.set_ylabel("图像数量 (张)")
    ax1.set_title("DDI 肤色分组分布（锁定 651 张图像）")
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    # Right: PAD by age group (lesion level)
    order = ["<50", "50-64", ">=65"]
    pad_age = pad_age.set_index("age_group").loc[order].reset_index()
    age_names = ["<50 岁\n(青年/中年早期)", "50-64 岁\n(中年)", ">=65 岁\n(老年)"]
    ben_pad = pad_age["benign_lesions"].to_numpy()
    mal_pad = pad_age["malignant_lesions"].to_numpy()
    ax2.bar(x, ben_pad, w, label="良性病变 (NEV/SEK)", color=SKY, edgecolor="white")
    ax2.bar(x, mal_pad, w, bottom=ben_pad, label="恶性病变 (BCC/SCC/MEL)", color=RED, edgecolor="white")
    for i, (b, m) in enumerate(zip(ben_pad, mal_pad)):
        tot = b + m
        ax2.text(i, tot + 12, f"总计 {tot}\n恶性 {m} ({100*m/tot:.1f}%)",
                 ha="center", va="bottom", fontsize=8.8, color=DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(age_names)
    ax2.set_ylim(0, 620)
    ax2.set_ylabel("病变数量 (个)")
    ax2.set_title("PAD-UFES-20 年龄分组分布（1224 个锁定病变）")
    clean_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    save_fig(fig, "fig03_cohort_distribution.png")


# --------------------------------------------------------------------------- #
# Fig 04: Data Cleaning Flowchart (DDI + PAD)
# --------------------------------------------------------------------------- #
def fig04_cleaning_flowchart():
    fig, ax = plt.subplots(figsize=(12.4, 5.9))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.96, "两个数据集的数据清洗与纳入排除流程",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=DARK)

    # Left column: DDI (x in [0.02, 0.47])
    ax.text(0.18, 0.89, "DDI 数据集（肤色公平性主线）",
            ha="center", va="center", fontsize=11, fontweight="bold", color=BLUE)
    add_box(ax, 0.02, 0.74, 0.31, 0.11, "原始 DDI 数据集",
            fc="#EBF5FB", ec=BLUE, bold=True, subtext="656 张图像 | 171 例恶性 | 570 名患者")
    arrow(ax, 0.175, 0.74, 0.175, 0.64, color=BLUE)
    add_box(ax, 0.02, 0.51, 0.31, 0.12, "图像内容与重复审计",
            fc=LIGHT_BG, ec=GRAY, bold=True, subtext="发现 4 对同图异编码重复图像")
    add_box(ax, 0.35, 0.51, 0.13, 0.12, "排除 5 张",
            fc="#FDEDEC", ec=RED, bold=True, subtext="3 低分辨率副本\n2 肤色冲突剔除", fontsize=8.3)
    arrow(ax, 0.33, 0.57, 0.35, 0.57, color=RED)
    arrow(ax, 0.175, 0.51, 0.175, 0.40, color=BLUE)
    add_box(ax, 0.02, 0.26, 0.31, 0.13, "锁定 DDI 分析集",
            fc="#E8F8F5", ec=GREEN, bold=True, subtext="651 张图像 | 166 例恶性 (25.5%)\nFST I-II: 204 | III-IV: 240 | V-VI: 207")
    arrow(ax, 0.175, 0.26, 0.175, 0.16, color=GREEN)
    add_box(ax, 0.02, 0.04, 0.31, 0.11, "5×4 嵌套分层交叉验证",
            fc="#E8F8F5", ec=GREEN, bold=True, subtext="按 肤色 × 良恶性 六层联合键划分")

    # Right column: PAD (x in [0.53, 0.99])
    ax.text(0.69, 0.89, "PAD-UFES-20 数据集（年龄公平性主线）",
            ha="center", va="center", fontsize=11, fontweight="bold", color=ORANGE)
    add_box(ax, 0.53, 0.74, 0.31, 0.11, "原始 PAD 发布集",
            fc="#FEF5E7", ec=ORANGE, bold=True, subtext="2298 张图像 | 1891 病变 | 1373 名患者")
    arrow(ax, 0.685, 0.74, 0.685, 0.65, color=ORANGE)
    add_box(ax, 0.53, 0.54, 0.31, 0.10, "肿瘤二分类筛选 (P1-P2)",
            fc=LIGHT_BG, ec=GRAY, bold=True, subtext="保留 BCC/SCC/MEL (恶性) 与 NEV/SEK (良性)")
    add_box(ax, 0.855, 0.53, 0.125, 0.12, "排除 730 张",
            fc="#FDEDEC", ec=RED, bold=True, subtext="光化性角化病 (ACK)\n留作敏感性分析", fontsize=8.0)
    arrow(ax, 0.84, 0.59, 0.855, 0.59, color=RED)
    arrow(ax, 0.685, 0.54, 0.685, 0.46, color=ORANGE)
    add_box(ax, 0.53, 0.35, 0.31, 0.10, "重复与同图两诊断裁决 (P3-P4)",
            fc=LIGHT_BG, ec=GRAY, bold=True, subtext="肿瘤余 1568 张 -> 剔除 22 张冲突与冗余")
    arrow(ax, 0.685, 0.35, 0.685, 0.27, color=ORANGE)
    add_box(ax, 0.53, 0.16, 0.31, 0.10, "整体分类队列（锁定）",
            fc="#E8F8F5", ec=GREEN, bold=True, subtext="1546 图像 | 1236 病变 | 966 患者")
    arrow(ax, 0.685, 0.16, 0.685, 0.09, color=GREEN)
    add_box(ax, 0.53, 0.01, 0.31, 0.08, "年龄公平性队列 (<50 / 50-64 / >=65)",
            fc="#E8F8F5", ec=GREEN, bold=True, subtext="剔除 5 名跨组冲突患者 -> 1532 图 / 1224 病变 / 961 人", fontsize=8.6)

    save_fig(fig, "fig04_cleaning_flowchart.png")


# --------------------------------------------------------------------------- #
# Fig 05: Six-Model Architecture & Nested CV Pipeline
# --------------------------------------------------------------------------- #
def fig05_model_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.95, "四档六个对比模型的特征提取、分类器设计与无泄漏嵌套交叉验证框架",
            ha="center", va="center", fontsize=13, fontweight="bold", color=DARK)

    # Column 1: Input
    add_box(ax, 0.02, 0.36, 0.13, 0.28, "原始临床图像\n(基线 P0)",
            fc="#EBF5FB", ec=BLUE, bold=True, subtext="RGB 转换\n不加类别权重\n保留真实先验概率", fontsize=9.2)

    # Column 2: Feature extraction
    feats = [
        (0.72, "第一档：颜色统计", "24 维 (RGB+HSV\n均值/标准差/Q25/Q75)", "#F4F6F7", GRAY),
        (0.50, "第二档：颜色+对比度", "36 维 (M1 + 中心50%与\n外周均值差及相对对比度)", "#FEF5E7", ORANGE),
        (0.28, "第四档 A：ResNet50", "2048 维 (冻结 ImageNet\n卷积主干倒数第二层)", "#EBF5FB", BLUE),
        (0.06, "第四档 B：ViT-B/16", "768 维 (冻结 ImageNet\n自注意力倒数第二层)", "#E8F8F5", GREEN),
    ]
    for y, t1, t2, fc, ec in feats:
        add_box(ax, 0.20, y, 0.22, 0.17, t1, fc=fc, ec=ec, bold=True, subtext=t2, fontsize=8.8)
        arrow(ax, 0.152, 0.50, 0.198, y + 0.085, color=GRAY)

    # Column 3: Classifiers
    clfs = [
        (0.74, "M1: L2 逻辑回归", "折内标准化 + 调优 C", "#F4F6F7", GRAY, 0.805),
        (0.59, "M2: L2 逻辑回归", "折内标准化 + 调优 C", "#FEF5E7", ORANGE, 0.585),
        (0.45, "M3a: 随机森林", "300 棵树, 限深调优", "#FEF5E7", ORANGE, 0.585),
        (0.31, "M3b: RBF-SVM", "核分类 + Platt 概率", "#F5EEF8", PURPLE, 0.585),
        (0.18, "M4a: 线性探针", "L2 逻辑回归调优 C", "#EBF5FB", BLUE, 0.365),
        (0.04, "M4b: 线性探针", "L2 逻辑回归调优 C", "#E8F8F5", GREEN, 0.145),
    ]
    for y, t1, t2, fc, ec, src_y in clfs:
        add_box(ax, 0.48, y, 0.19, 0.11, t1, fc=fc, ec=ec, bold=True, subtext=t2, fontsize=8.7)
        arrow(ax, 0.422, src_y, 0.478, y + 0.055, color=ec)

    # Column 4: Nested CV & Calibration
    add_box(ax, 0.72, 0.52, 0.25, 0.34, "无泄漏嵌套交叉验证",
            fc="#F8F9F9", ec=DARK, bold=True,
            subtext="外层 5 折 × 内层 4 折\n(PAD 按患者不跨折)\n内层 log-loss 选超参\n内层 OOF 标定 80% 特异度阈值", fontsize=8.8)
    add_box(ax, 0.72, 0.10, 0.25, 0.32, "折外评价与公平性推断",
            fc="#E8F8F5", ec=GREEN, bold=True,
            subtext="PAD 多图取算术平均至病变级\n指标: 敏感度/特异度/F1/AUC/Brier\nBootstrap CI + Holm 多重比较校正", fontsize=8.8)
    for _, _, _, _, _, _ in []:
        pass
    for y_c in [0.79, 0.64, 0.50, 0.36, 0.23, 0.09]:
        arrow(ax, 0.672, y_c, 0.718, 0.68 if y_c > 0.4 else 0.30, color=GRAY)
    arrow(ax, 0.845, 0.518, 0.845, 0.424, color=GREEN)

    save_fig(fig, "fig05_model_architecture.png")


# --------------------------------------------------------------------------- #
# Fig 06: Statistical Methods Visual Guide
# --------------------------------------------------------------------------- #
def fig06_stats_methods_guide():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.2), gridspec_kw={"wspace": 0.48})

    # Panel 1: Confusion Matrix schematic
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 2)
    ax1.set_xticks([0.5, 1.5])
    ax1.set_xticklabels(["预测良性 (0)", "预测恶性 (1)"])
    ax1.set_yticks([0.5, 1.5])
    ax1.set_yticklabels(["真实恶性 (1)", "真实良性 (0)"])
    cells = [
        (0, 1, "TN\n正确排除", "#E8F8F5", GREEN),
        (1, 1, "FP\n误诊 (1-特异度)", "#FEF5E7", ORANGE),
        (0, 0, "FN\n漏诊 (1-敏感度)", "#FDEDEC", RED),
        (1, 0, "TP\n正确检出 (敏感度)", "#EBF5FB", BLUE),
    ]
    for x, y, txt, fc, ec in cells:
        rect = mpatches.Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=fc, edgecolor=ec, lw=1.6)
        ax1.add_patch(rect)
        ax1.text(x + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=DARK)
    ax1.set_title("1. 混淆矩阵与漏诊/误诊权衡")
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # Panel 2: ROC & Operating point
    fpr = np.linspace(0, 1, 200)
    tpr_hi = np.power(fpr, 0.38)
    tpr_lo = np.power(fpr, 0.72)
    ax2.plot(fpr, tpr_hi, color=BLUE, lw=2.2, label="较优模型 (AUC 高)")
    ax2.plot(fpr, tpr_lo, color=GRAY, lw=1.8, linestyle="-.", label="基线模型 (AUC 低)")
    ax2.plot([0, 1], [0, 1], ":", color="#999999", lw=1.2, label="随机猜测 (0.5)")
    ax2.axvline(0.20, color=RED, linestyle="--", lw=1.3)
    ax2.scatter([0.20, 0.20], [0.20 ** 0.38, 0.20 ** 0.72], color=[BLUE, GRAY], zorder=5, s=45)
    ax2.text(0.22, 0.14, "80% 特异度工作点\n(FPR = 0.20)", color=RED, fontsize=8.5)
    ax2.set_xlabel("假阳性率 (1 - 特异度)")
    ax2.set_ylabel("真阳性率 (敏感度)")
    ax2.set_title("2. ROC 曲线与固定特异度标定")
    clean_ax(ax2, grid_axis="both")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

    # Panel 3: Forest plot & Holm logic
    y_pos = np.array([3, 2, 1])
    pts = np.array([-0.23, -0.21, +0.04])
    los = np.array([-0.41, -0.38, -0.15])
    his = np.array([-0.06, -0.04, +0.24])
    cols = [RED, ORANGE, BLUE]
    lbls = ["显著落差\n(不跨0且Holm<0.05)", "仅原始显著\n(Holm校正>=0.05)", "区间跨零\n(证据不足, ≠公平)"]
    ax3.axvline(0, color=DARK, linestyle="--", lw=1.2)
    for yp, pt, lo, hi, c in zip(y_pos, pts, los, his, cols):
        ax3.errorbar(pt, yp, xerr=[[pt - lo], [hi - pt]], fmt="o", color=c, capsize=4, lw=2, markersize=6)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(lbls, fontsize=8.3)
    ax3.set_xlim(-0.50, 0.35)
    ax3.set_ylim(0.4, 3.6)
    ax3.set_xlabel("组间指标差值 (95% Bootstrap CI)")
    ax3.set_title("3. 置信区间判读与 Holm 校正")
    clean_ax(ax3, grid_axis="x")

    save_fig(fig, "fig06_stats_methods_guide.png")


# --------------------------------------------------------------------------- #
# Fig 07: DDI Performance & Fairness by Skin Tone
# --------------------------------------------------------------------------- #
def fig07_ddi_performance_fairness():
    ddi = json.loads((DDI_TAB / "stats_results.json").read_text(encoding="utf-8"))
    scopes = [("FST I-II", "FST I-II (浅)", SKY),
              ("FST III-IV", "FST III-IV (中)", ORANGE),
              ("FST V-VI", "FST V-VI (深)", RED)]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"wspace": 0.24})
    panels = [("sens", "敏感度 (Sensitivity)"),
              ("spec", "实际特异度 (Specificity)"),
              ("auc", "判别力 (ROC-AUC)")]

    x = np.arange(len(MODELS))
    w = 0.25
    for ax, (metric_key, title) in zip(axes, panels):
        for j, (sc_key, sc_lbl, col) in enumerate(scopes):
            vals = [ddi["metrics"][m][sc_key][metric_key]["point"] for m in MODELS]
            los = [ddi["metrics"][m][sc_key][metric_key]["ci95"][0] for m in MODELS]
            his = [ddi["metrics"][m][sc_key][metric_key]["ci95"][1] for m in MODELS]
            err_lo = [max(0.0, v - lo) for v, lo in zip(vals, los)]
            err_hi = [max(0.0, hi - v) for v, hi in zip(vals, his)]
            offset = (j - 1) * w
            ax.bar(x + offset, vals, w, label=sc_lbl, color=col, alpha=0.88, edgecolor="white")
            ax.errorbar(x + offset, vals, yerr=[err_lo, err_hi], fmt="none",
                        ecolor=DARK, elinewidth=1.0, capsize=2.2)
        if metric_key == "spec":
            ax.axhline(0.80, color=DARK, linestyle="--", lw=1.1, label="80% 目标特异度")
        if metric_key == "auc":
            ax.axhline(0.50, color="#999999", linestyle=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8.0, rotation=18, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        clean_ax(ax)
        if metric_key == "sens":
            ax.set_ylabel("指标值 (点估计 ± 95% CI)")
            ax.legend(loc="upper left", fontsize=8.2, frameon=True)
        elif metric_key == "spec":
            ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle("DDI 数据集各肤色组分类性能对比（80% 目标特异度工作点，n=651）",
                 fontsize=12.5, fontweight="bold", y=1.02, color=DARK)
    save_fig(fig, "fig07_ddi_performance_fairness.png")


# --------------------------------------------------------------------------- #
# Fig 08: DDI ROC Curves & Sensitivity Gap Forest Plot
# --------------------------------------------------------------------------- #
def fig08_ddi_gap_forest_roc():
    ddi = json.loads((DDI_TAB / "stats_results.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(DDI_PRED / "oof_probabilities.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"wspace": 0.34, "width_ratios": [1.0, 1.15]})

    # Left: ROC curves
    for m in MODELS:
        sub = oof[oof["model"] == m]
        fpr, tpr, _ = roc_curve(sub["malignant"], sub["prob"])
        auc_pt = ddi["metrics"][m]["Overall"]["auc"]["point"]
        lo, hi = ddi["metrics"][m]["Overall"]["auc"]["ci95"]
        ax1.plot(fpr, tpr, lw=2.0, color=MODEL_COLORS[m], linestyle=MODEL_LINESTYLES[m],
                 label=f"{MODEL_SHORT[m]} (AUC {auc_pt:.3f}, {lo:.3f}-{hi:.3f})")
    ax1.plot([0, 1], [0, 1], ":", color="#999999", lw=1.2)
    ax1.set_xlabel("假阳性率 (1 - 特异度)")
    ax1.set_ylabel("真阳性率 (敏感度)")
    ax1.set_title("DDI 整体 ROC 曲线对比 (n=651)")
    clean_ax(ax1, grid_axis="both")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Right: Forest plot of Delta Sens (V-VI - I-II)
    y_pos = np.arange(len(MODELS))[::-1]
    ax2.axvline(0, color=DARK, linestyle="--", lw=1.3)
    for yp, m in zip(y_pos, MODELS):
        g = ddi["gap"][m]
        pt = g["dsens"]
        lo, hi = g["dsens_ci95"]
        p_raw = g["dsens_p_raw"]
        p_holm = g["dsens_p_holm"]
        sig_holm = p_holm < 0.05
        col = RED if sig_holm else (ORANGE if p_raw < 0.05 else BLUE)
        ax2.errorbar(pt, yp, xerr=[[pt - lo], [hi - pt]], fmt="o",
                     color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=7)
        tag = "*" if sig_holm else ("(未过Holm)" if p_raw < 0.05 else "")
        ax2.text(0.28, yp,
                 f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={p_raw:.3f} / Holm={p_holm:.3f} {tag}",
                 va="center", ha="left", fontsize=8.2, color=col if sig_holm else DARK,
                 fontweight="bold" if sig_holm else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_SHORT[m] for m in MODELS], fontsize=9.2)
    ax2.set_xlim(-0.52, 0.92)
    ax2.set_ylim(-0.6, len(MODELS) - 0.4)
    ax2.set_xlabel("深浅肤色敏感度落差 ΔSens (FST V-VI − FST I-II)")
    ax2.set_title("深浅肤色敏感度落差森林图（含 Holm 校正）")
    clean_ax(ax2, grid_axis="x")

    save_fig(fig, "fig08_ddi_gap_forest_roc.png")


# --------------------------------------------------------------------------- #
# Fig 09: DDI Threshold Sensitivity & Preprocessing Negative Result
# --------------------------------------------------------------------------- #
def fig09_ddi_threshold_preprocess():
    kp = pd.read_csv(DDI_TAB / "Table8_Key_Point_Inference.csv")
    prep = pd.read_csv(DDI_TAB / "Table9_Preprocess_Comparison.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"wspace": 0.28})

    # Left: Delta Sens across 3 key operating points
    ops = [("specificity=0.8", "特异度 0.80 (主设定)", BLUE),
           ("accuracy=0.7", "准确率 0.70", ORANGE),
           ("sensitivity=0.8", "敏感度 0.80", GREEN)]
    x = np.arange(len(MODELS))
    w = 0.25
    ax1.axhline(0, color=DARK, linestyle="--", lw=1.1)
    for j, (op_key, lbl, col) in enumerate(ops):
        sub = kp[kp["Key point"] == op_key].set_index("Model").loc[MODELS]
        vals = sub["Delta Sens"].to_numpy()
        ax1.bar(x + (j - 1) * w, vals, w, label=lbl, color=col, alpha=0.88, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8.3)
    ax1.set_ylim(-0.32, 0.30)
    ax1.set_ylabel("ΔSens (FST V-VI − FST I-II)")
    ax1.set_title("DDI 不同工作点下的敏感度落差反转")
    clean_ax(ax1)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Right: P0-P3 ROC-AUC for M2 & M4a
    arms = ["P0", "P1", "P2", "P3"]
    arm_labels = ["P0\n原图", "P1\n去干扰+裁剪", "P2\nP1+亮度拉伸", "P3\nP1+数据增强"]
    xa = np.arange(len(arms))
    w2 = 0.34
    for j, (m, col) in enumerate([("M2", ORANGE), ("M4a", BLUE)]):
        sub = prep[prep["Model"] == m].set_index("Arm").loc[arms]
        aucs = sub["Overall ROC-AUC"].to_numpy()
        senss = sub["Overall Sensitivity"].to_numpy()
        bars = ax2.bar(xa + (j - 0.5) * w2, aucs, w2, label=f"{MODEL_SHORT[m]} (AUC)", color=col, alpha=0.88)
        for xi, a, s in zip(xa + (j - 0.5) * w2, aucs, senss):
            ax2.text(xi, a + 0.012, f"{a:.3f}\n(Sens {s:.2f})", ha="center", va="bottom", fontsize=7.6, color=DARK)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(arm_labels, fontsize=8.8)
    ax2.set_ylim(0.40, 0.84)
    ax2.set_ylabel("整体 ROC-AUC")
    ax2.set_title("DDI 预处理方案 P0-P3 对比（P1-P3 未超越 P0）")
    clean_ax(ax2)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    save_fig(fig, "fig09_ddi_threshold_preprocess.png")


# --------------------------------------------------------------------------- #
# Fig 10: PAD Performance by Age Group
# --------------------------------------------------------------------------- #
def fig10_pad_performance_by_age():
    pad = json.loads((PAD_TAB / "pad_stats_results.json").read_text(encoding="utf-8"))
    scopes = [("<50", "<50 岁 (n=284)", SKY),
              ("50-64", "50-64 岁 (n=422)", ORANGE),
              (">=65", ">=65 岁 (n=518)", RED)]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"wspace": 0.24})
    panels = [("sens", "敏感度 (Sensitivity)"),
              ("spec", "实际特异度 (Specificity)"),
              ("auc", "判别力 (ROC-AUC)")]

    x = np.arange(len(MODELS))
    w = 0.25
    for ax, (metric_key, title) in zip(axes, panels):
        for j, (sc_key, sc_lbl, col) in enumerate(scopes):
            vals = [pad["metrics"][m][sc_key][metric_key]["point"] for m in MODELS]
            los = [pad["metrics"][m][sc_key][metric_key]["ci95"][0] for m in MODELS]
            his = [pad["metrics"][m][sc_key][metric_key]["ci95"][1] for m in MODELS]
            err_lo = [max(0.0, v - lo) for v, lo in zip(vals, los)]
            err_hi = [max(0.0, hi - v) for v, hi in zip(vals, his)]
            offset = (j - 1) * w
            ax.bar(x + offset, vals, w, label=sc_lbl, color=col, alpha=0.88, edgecolor="white")
            ax.errorbar(x + offset, vals, yerr=[err_lo, err_hi], fmt="none",
                        ecolor=DARK, elinewidth=1.0, capsize=2.2)
        if metric_key == "spec":
            ax.axhline(0.80, color=DARK, linestyle="--", lw=1.1, label="80% 目标特异度")
        if metric_key == "auc":
            ax.axhline(0.50, color="#999999", linestyle=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8.0, rotation=18, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        clean_ax(ax)
        if metric_key == "sens":
            ax.set_ylabel("指标值 (点估计 ± 95% 患者聚类 CI)")
            ax.legend(loc="upper left", fontsize=8.0, frameon=True)
        elif metric_key == "spec":
            ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle("PAD-UFES-20 各年龄组分类性能对比（80% 目标特异度工作点，1224 病变 / 961 患者）",
                 fontsize=12.5, fontweight="bold", y=1.02, color=DARK)
    save_fig(fig, "fig10_pad_performance_by_age.png")


# --------------------------------------------------------------------------- #
# Fig 11: PAD ROC Curves & Age-Gap Forest Plot
# --------------------------------------------------------------------------- #
def fig11_pad_gap_forest_roc():
    pad = json.loads((PAD_TAB / "pad_stats_results.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(PAD_PRED / "pad_oof_lesion_probs.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"wspace": 0.30, "width_ratios": [1.0, 1.32]})

    # Left: Overall ROC curves (1236 lesions)
    for m in MODELS:
        sub = oof[oof["model"] == m]
        fpr, tpr, _ = roc_curve(sub["label"], sub["prob"])
        auc_pt = pad["metrics"][m]["Overall"]["auc"]["point"]
        lo, hi = pad["metrics"][m]["Overall"]["auc"]["ci95"]
        ax1.plot(fpr, tpr, lw=2.0, color=MODEL_COLORS[m], linestyle=MODEL_LINESTYLES[m],
                 label=f"{MODEL_SHORT[m]} (AUC {auc_pt:.3f}, {lo:.3f}-{hi:.3f})")
    ax1.plot([0, 1], [0, 1], ":", color="#999999", lw=1.2)
    ax1.set_xlabel("假阳性率 (1 - 特异度)")
    ax1.set_ylabel("真阳性率 (敏感度)")
    ax1.set_title("PAD-UFES-20 整体 ROC 曲线 (1236 病变)")
    clean_ax(ax1, grid_axis="both")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Right: Forest plot of Delta Sens & Delta Spec (>=65 minus <50)
    y_pos = np.arange(len(MODELS))[::-1]
    ax2.axvline(0, color=DARK, linestyle="--", lw=1.3)
    all_pts = []
    for yp, m in zip(y_pos, MODELS):
        pr = pad["group_tests"][m]["pairs"][">=65 vs <50"]
        # Delta Sens (slightly up)
        pt_s, (lo_s, hi_s) = pr["dsens"], pr["dsens_ci95"]
        p_hs = pr["dsens_p_holm_6models"]
        # Delta Spec (slightly down)
        pt_p, (lo_p, hi_p) = pr["dspec"], pr["dspec_ci95"]
        p_bp = pr["dspec_boot_p"]
        p_hp = pr["dspec_p_holm_6models"]
        all_pts.extend([lo_s, hi_s, lo_p, hi_p])

        if p_hp < 0.05:
            col_p, fw_p, tag_p = RED, "bold", " *"
        elif p_bp < 0.05:
            col_p, fw_p, tag_p = ORANGE, "normal", " (未过Holm)"
        else:
            col_p, fw_p, tag_p = GRAY, "normal", ""

        ax2.errorbar(pt_s, yp + 0.15, xerr=[[pt_s - lo_s], [hi_s - pt_s]], fmt="o",
                     color=BLUE, ecolor=BLUE, elinewidth=2.0, capsize=3.5, markersize=6,
                     label="ΔSens (敏感度差)" if yp == y_pos[0] else None)
        ax2.errorbar(pt_p, yp - 0.15, xerr=[[pt_p - lo_p], [hi_p - pt_p]], fmt="s",
                     color=col_p, ecolor=col_p, elinewidth=2.0, capsize=3.5, markersize=5.8,
                     label="ΔSpec (特异度差: 红=过Holm, 橙=仅原始<0.05)" if yp == y_pos[0] else None)
        ax2.text(0.20, yp + 0.15,
                 f"Sens {pt_s:+.3f} [{lo_s:+.3f}, {hi_s:+.3f}] p={pr['dsens_boot_p']:.3f}/Holm={p_hs:.3f}",
                 va="center", ha="left", fontsize=7.6, color=BLUE)
        ax2.text(0.20, yp - 0.15,
                 f"Spec {pt_p:+.3f} [{lo_p:+.3f}, {hi_p:+.3f}] p={p_bp:.3f}/Holm={p_hp:.3f}{tag_p}",
                 va="center", ha="left", fontsize=7.6, color=col_p, fontweight=fw_p)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_SHORT[m] for m in MODELS], fontsize=9.2)
    xmin = min(-0.32, min(all_pts) - 0.04)
    ax2.set_xlim(xmin, 1.18)
    ax2.set_ylim(-0.6, len(MODELS) - 0.3)
    ax2.set_xlabel("老年与青年组指标差值 (>=65 岁 − <50 岁)")
    ax2.set_title("PAD 年龄组敏感度与特异度落差森林图（含 Holm 校正）", pad=28)
    clean_ax(ax2, grid_axis="x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=8.0, frameon=True)

    save_fig(fig, "fig11_pad_gap_forest_roc.png")


# --------------------------------------------------------------------------- #
# Fig 12: PAD Operating Points & Cross-Dataset Runtime Comparison
# --------------------------------------------------------------------------- #
def fig12_pad_thresholds_runtime():
    pad = json.loads((PAD_TAB / "pad_stats_results.json").read_text(encoding="utf-8"))
    ddi = json.loads((DDI_TAB / "stats_results.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"wspace": 0.28})

    # Left: PAD Delta Sens across operating points
    ops = [("spec=0.80", "特异度 0.80 (主设定)", BLUE),
           ("acc=0.75", "准确率 0.75", ORANGE),
           ("sens=0.80", "敏感度 0.80", GREEN),
           ("youden_j", "Youden 指数", PURPLE)]
    x = np.arange(len(MODELS))
    w = 0.19
    ax1.axhline(0, color=DARK, linestyle="--", lw=1.1)
    for j, (op_key, lbl, col) in enumerate(ops):
        vals = [pad["operating_points"][op_key][m]["dsens"] for m in MODELS]
        ax1.bar(x + (j - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.88, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8.3)
    ax1.set_ylabel("ΔSens (>=65 岁 − <50 岁)")
    ax1.set_title("PAD 不同工作点下的年龄组敏感度差异")
    clean_ax(ax1)
    ax1.legend(loc="best", fontsize=8.0, frameon=True)

    # Right: Runtime vs AUC tradeoff on PAD (log x-axis)
    ddi_rt = pd.read_csv(DDI_TAB / "Table4_Runtime_Complexity_Tests.csv").set_index("Model")
    for m in MODELS:
        lat = pad["runtime"][m]["overall_median_ms"]
        auc_pad = pad["metrics"][m]["Overall"]["auc"]["point"]
        lat_ddi = float(str(ddi_rt.loc[m, "Overall median [IQR] (ms)"]).split()[0])
        auc_ddi = ddi["metrics"][m]["Overall"]["auc"]["point"]
        ax2.scatter(lat, auc_pad, s=95, color=MODEL_COLORS[m], marker="o",
                    edgecolor=DARK, linewidth=0.9, label=MODEL_SHORT[m])
        ax2.scatter(lat_ddi, auc_ddi, s=85, color=MODEL_COLORS[m],
                    marker="^", edgecolor=DARK, linewidth=0.7, alpha=0.80)
        pad_off_map = {"M1": (7, -3), "M2": (-22, 2), "M3a": (7, 6), "M3b": (7, -11), "M4a": (6, 5), "M4b": (6, 4)}
        ddi_off_map = {"M1": (-20, 6), "M2": (-22, -10), "M3a": (6, 5), "M3b": (6, -9), "M4a": (6, 4), "M4b": (6, 4)}
        ax2.annotate(m, (lat, auc_pad), textcoords="offset points", xytext=pad_off_map[m],
                     fontsize=8.5, fontweight="bold", color=MODEL_COLORS[m])
        ax2.annotate(m, (lat_ddi, auc_ddi), textcoords="offset points", xytext=ddi_off_map[m],
                     fontsize=7.8, color=GRAY)
    ax2.set_xscale("log")
    ax2.set_xlim(6, 205)
    ax2.set_ylim(0.54, 0.99)
    ax2.set_xlabel("单张图像中位处理与推理总耗时 (ms, 对数坐标)")
    ax2.set_ylabel("整体 ROC-AUC")
    ax2.set_title("计算耗时与判别力权衡（圆形=PAD，三角=DDI）")
    clean_ax(ax2, grid_axis="both")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, ncol=2)

    save_fig(fig, "fig12_pad_thresholds_runtime.png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ddi", "all"], default="all")
    args = parser.parse_args()

    pad_ready = (PAD_TAB / "pad_stats_results.json").exists()
    print(f"Building report figures (mode={args.mode}, pad_ready={pad_ready})...")

    fig01_project_roadmap(pad_done=pad_ready)
    fig02_dataset_samples()
    fig03_cohort_distribution()
    fig04_cleaning_flowchart()
    fig05_model_architecture()
    fig06_stats_methods_guide()
    fig07_ddi_performance_fairness()
    fig08_ddi_gap_forest_roc()
    fig09_ddi_threshold_preprocess()

    if args.mode == "all" and pad_ready:
        fig10_pad_performance_by_age()
        fig11_pad_gap_forest_roc()
        fig12_pad_thresholds_runtime()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
