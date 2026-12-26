"""Three paired standalone methods figures for the paper and Chinese guide.

Render at the intended two-column print width. PDFs embed fonts, SVG retains
editable text, and the PNGs carry 300 dpi. Input files contain aggregates.
"""
from itertools import combinations
import json
from pathlib import Path
import re

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
Q = ROOT / "outputs"
OUT = Q / "workflows"
INK, MID, BLUE, GREEN, ORANGE = "#102D4A", "#40586B", "#006CA6", "#007D64", "#B54C09"
PALE, TEAL, RULE, WHITE = "#E9F3FA", "#E7F5F0", "#BCD0DD", "#FFFFFF"
mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": WHITE,
                     "svg.hashsalt": "BME1323", "pdf.compression": 9})


def read(path):
    return json.loads((Q / path).read_text(encoding="utf-8"))


class Plate:
    def __init__(self, language, height):
        self.zh = language == "ZH"
        self.h = height
        self.font = "Microsoft YaHei" if self.zh else "Times New Roman"
        self.f = plt.figure(figsize=(7.12, 7.12 * height / 1000), dpi=300, facecolor=WHITE)
        self.limits = []

    def pick(self, en, zh):
        return zh if self.zh else en

    def xy(self, x, y):
        return x/1000, 1-y/self.h

    def text(self, x, y, en, zh=None, *, size=8.9, bold=False, c=INK, align="left", width=1000):
        body = self.pick(en, zh) if zh is not None else en
        t = self.f.text(*self.xy(x, y), body, va="center", ha=align, color=c,
                        fontfamily=self.font, fontsize=size*(.936 if self.zh else 1),
                        fontweight="bold" if bold else "normal", linespacing=1.26)
        self.limits.append((t, width))

    def rect(self, x, y, w, h, c):
        self.f.add_artist(Rectangle(self.xy(x, y+h), w/1000, h/self.h, transform=self.f.transFigure,
                                   facecolor=c, edgecolor="none", zorder=-1))

    def line(self, x, y, u, v, c=RULE, lw=.74, style="-"):
        p, q = self.xy(x, y), self.xy(u, v)
        self.f.add_artist(Line2D([p[0], q[0]], [p[1], q[1]], transform=self.f.transFigure,
                                 lw=lw, color=c, linestyle=style, solid_capstyle="butt"))

    def arrow(self, x, y, u, v, c=BLUE):
        self.f.add_artist(FancyArrowPatch(self.xy(x, y), self.xy(u, v), transform=self.f.transFigure,
                          arrowstyle="-|>", lw=1.15, shrinkA=0, shrinkB=0, mutation_scale=8, color=c))

    def rule_title(self, x, w, en, zh, c=BLUE, y=29):
        self.text(x, y, en, zh, size=11.6, bold=True, c=c, width=w)
        self.line(x, y+23, x+w, y+23, c, 1.15)

    def save(self, file):
        self.f.canvas.draw()
        r = self.f.canvas.get_renderer()
        boxes = []
        for t, width in self.limits:
            box = t.get_window_extent(r)
            bounds = 1000 * box.width / self.f.bbox.width
            if bounds > width or not all(self.f.bbox.contains(*v) for v in box.get_points()):
                raise ValueError(f"{file}: {t.get_text()!r} needs {bounds:.1f} of {width}")
            boxes.append((t.get_text(), box))
        for (s, a), (t, b) in combinations(boxes, 2):
            if a.overlaps(b):
                raise ValueError(f"{file}: text collision {s} // {t}")
        file.parent.mkdir(parents=True, exist_ok=True)
        for ext in ["pdf", "svg", "png"]:
            self.f.savefig(file.with_suffix("."+ext), dpi=300, metadata=(
                {"CreationDate": None, "ModDate": None} if ext == "pdf" else
                {"Date": None} if ext == "svg" else {}))
        plt.close(self.f)
        with fitz.open(file.with_suffix(".pdf")) as doc:
            page = doc[0]
            assert not page.get_images() and len(doc) == 1
            t = page.get_text()
            assert ("病" in t) if self.zh else not re.search(r"[\u3400-\u9fff]", t)
            assert "\ufffd" not in t
            fonts = sorted({row[3].split("+")[-1] for row in page.get_fonts()})
            assert all(row[1] == "ttf" for row in page.get_fonts()), fonts
            assert all(page.rect.contains(fitz.Rect(w[:4])) for w in page.get_text("words"))
        with Image.open(file.with_suffix(".png")) as im:
            assert abs(im.info["dpi"][0]-300)<.02
            return {"labels": len(boxes), "fonts": fonts, "pixels": im.size, "dpi": 300,
                    "text_intersections": 0, "vector_pdf": True}


def cohorts(lang):
    p = Plate(lang, 478)
    data = read("reviewed/pad/cohort_reconciliation.json")
    assert (data["raw_images"], data["ack_images"], data["duplicate_exclusions"]["post_ack"]) == (2298, 730, 22)
    assert (data["overall"]["patients"], data["overall"]["lesions"]) == (966, 1236)
    assert (data["age_cohort"]["patients"], data["age_cohort"]["lesions"]) == (961, 1224)
    ddi = read("ddi/tables/stats_results.json")["metrics"]["M4a"]
    assert (ddi["Overall"]["n"], ddi["Overall"]["n_malignant"]) == (651, 166)
    p.rule_title(14, 460, "A    DDI   /   Skin type", "A    DDI   /   肤色分组", BLUE)
    p.rule_title(526, 460, "B    PAD-UFES-20   /   Age", "B    PAD-UFES-20   /   年龄分组", GREEN)
    p.line(500, 12, 500, 462)
    for x, c, bg, rows in [
        (14, BLUE, PALE, [
            ("656 original images", "原始数据有 656 张图像",
             "Clinical photographs with biopsy diagnoses", "临床照片均有病理诊断"),
            ("651 images after duplicate review", "清除重复与冲突后保留 651 张",
             "Remove 3 copies and 2 conflicting skin labels", "去掉 3 张重复图和 2 张肤色标注冲突的图"),
            ("651 images for discrimination", "651 张图像用于总体评估",
             "166 malignant and 485 benign", "166 张恶性，485 张良性"),
            ("166 malignant images for sensitivity", "按 166 张恶性图像计算敏感度",
             "FST I–II, III–IV and V–VI     45  /  73  /  48", "FST I–II、III–IV、V–VI 组各有 45、73、48 张")]),
        (526, GREEN, TEAL, [
            ("2,298 original images", "原始数据有 2,298 张图像",
             "Smartphone photographs from 1,373 patients", "来自 1,373 名患者的手机照片"),
            ("1,546 retained images", "按纳排规则保留 1,546 张",
             "Exclude 730 actinic keratoses, then 22 on review", "去掉 730 张日光性角化病图像，查重再去掉 22 张"),
            ("1,236 lesions from 966 patients", "966 名患者的 1,236 个病灶",
             "823 malignant and 413 benign", "823 个恶性，413 个良性"),
            ("1,224 lesions from 961 patients", "961 名患者的 1,224 个病灶",
             "Exclude 5 patients recorded in two age bands", "年龄记录跨组的 5 人只退出年龄分析")])
    ]:
        for i, (title, cn, sub, zsub) in enumerate(rows):
            y = 84 + i*88
            if i == 3:
                p.rect(x, y-19, 460, 67, bg)
            p.rect(x+11, y-7, 13, 13, c)
            p.text(x+41, y, title, cn, size=10.1, bold=True, width=416)
            p.text(x+41, y+27, sub, zsub, size=8.7, c=MID, width=415)
            if i < 3:
                p.arrow(x+17.5, y+14, x+17.5, y+68, c)
    p.text(14, 428, "Images define the evaluation unit.", "每张图像计一次。", bold=True, c=BLUE, width=460)
    p.text(14, 455, "Patient identifiers were unavailable.", "现有数据无法把同一患者的图像关联起来。", c=MID, width=460)
    p.text(526, 428, "404 benign lesions contribute to specificity.", "按 404 个良性病灶计算年龄组特异度。", bold=True, c=GREEN, width=460)
    p.text(526, 455, "Ages <50, 50–64 and ≥65     180  /  109  /  115", "<50、50–64、≥65 岁组各有 180、109、115 个。", c=MID, width=460)
    return p


def validation(lang):
    p = Plate(lang, 456)
    p.rule_title(14, 972, "Nested cross-validation   /   One of five outer splits",
                 "嵌套交叉验证   /   以五轮外层划分中的一轮为例")
    p.text(14, 81, "DDI splits images by skin type and outcome. PAD keeps each patient’s lesions in one fold.",
           "DDI 按肤色和良恶性分层划分图像。PAD 按患者划分，同一人的所有病灶始终在同一折。", width=970, size=9.25)
    for j in range(5):
        x = 14+196*j
        p.rect(x, 110, 188, 43, PALE if j<4 else TEAL)
        p.text(x+94, 131.5, f"Training fold {j+1}" if j<4 else "Held-out fold",
               f"训练折 {j+1}" if j<4 else "留出测试折", align="center", bold=True,
               c=BLUE if j<4 else GREEN, width=181)
    p.line(14, 164, 790, 164, BLUE)
    for x in (14,790):
        p.line(x, 158, x, 164, BLUE)
    p.arrow(402, 164, 402, 186)
    p.arrow(892, 156, 892, 186, GREEN)
    p.text(403, 206, "Development data only", "只用外层训练数据", align="center", bold=True, c=BLUE, size=10.2, width=640)
    p.text(892, 206, "Set aside", "暂不使用", align="center", bold=True, c=GREEN, size=10.2, width=184)
    p.line(797, 177, 797, 313, RULE, .8, "--")
    p.rect(14, 232, 776, 81, PALE)
    for x, en, zh, detail, zhdetail, width in [
        (132, "Four inner folds", "内层再分四折", "Fit on three folds\nPredict the fourth", "用其中三折拟合\n预测剩下的一折", 225),
        (387, "Pool predictions", "拼接内层折外预测", "Choose settings\nand threshold", "选择超参数\n并确定分类阈值", 206),
        (665, "Refit the model", "重拟合并锁定", "Use all four outer\ntraining folds", "用全部外层训练数据\n重拟合模型", 235)]:
        p.text(x, 250, en, zh, bold=True, align="center", width=width, size=9.1)
        p.text(x, 286, detail, zhdetail, c=MID, align="center", width=width, size=8.5)
    p.arrow(235, 272, 276, 272)
    p.arrow(500, 272, 542, 272)
    p.arrow(892, 228, 892, 329, GREEN)
    p.arrow(665, 316, 665, 330)
    p.rect(14, 334, 972, 55, TEAL)
    p.text(31, 361.5, "Score the held-out fold once", "测试折只预测一次", bold=True, size=9.6, c=GREEN, width=300)
    p.text(344, 361.5, "For PAD, average image probabilities within each lesion before classifying.",
           "PAD 先对同一病灶各张图像的概率取均值，再用锁定的阈值分类。", size=8.75, width=632)
    p.text(14, 420, "Repeat across all five test folds. Compare models on the same images or lesions.",
           "轮换五个外层测试折。每个模型都在同一批图像或病灶上接受评价。", size=9.05, bold=True, width=965)
    p.text(14, 444, "For paired intervals, resample images within DDI strata or whole patients within PAD strata.",
           "配对估计区间时，DDI 在层内重抽图像，PAD 在层内重抽患者并带上其全部病灶。", size=8.7, c=MID, width=963)
    return p

def disparity(lang):
    p = Plate(lang, 488)
    base = read("fairness/tables/fair_training_results.json")["pad"]
    rows = [base["models"]["M4b_"+a] for a in ("A0_ERM", "A2_GroupDRO")]
    specs = np.array([[r["groups"][a]["spec"] for a in ("<50","50-64",">=65")] for r in rows])
    dif = specs[:,2]-specs[:,0]
    span = np.ptp(specs, axis=1)
    low = specs.min(axis=1)
    delta = [dif[1]-dif[0], span[0]-span[1], low[1]-low[0]]
    comp = base["comparisons"]["M4b_A2_GroupDRO vs M4b_A0_ERM"]
    np.testing.assert_allclose(delta, [comp[k]["point"] for k in ("dd_ext_gap","d_abs_gap","d_worst")])
    p.rule_title(14,972, "PAD   /   Three ways to compare specificity for the same benign lesions",
                 "PAD   /   用同一批良性病灶比较特异度的三种变化")
    p.text(17,86,"ViT-B/16", "ViT-B/16 分类头", bold=True, c=MID, width=219)
    for x, en, zh in [(351,"Age <50","<50 岁"),(595,"Age 50–64","50–64 岁"),(838,"Age ≥65","≥65 岁")]:
        p.text(x,86,en,zh,align="center",width=222,c=MID,bold=True)
    for i, (en, zh, bg, c) in enumerate([("Standard fit","常规训练",PALE,BLUE),("Group DRO","Group DRO 训练",TEAL,GREEN)]):
        y=127+56*i
        p.rect(14,y-23,972,46,bg)
        p.text(29,y,en,zh,bold=True,c=c,width=198)
        for x, a, n in zip([351,595,838],specs[i],[180,109,115]):
            p.text(x, y, f"{round(n*a)} / {n}    ({a:.1%})", align="center", bold=True, size=9.6, width=226)
    p.text(14,233,"Each percentage counts benign lesions classified correctly. The lowest group shifts from ≥65 to 50–64.",
           "分子是判对的良性病灶数。特异度最低的组从 ≥65 岁组变为 50–64 岁组。",c=MID,width=969)
    for j,(x,en,zh,body,cbody,before,after) in enumerate([
        (166,"Signed gap","两端的有符号差","Oldest minus youngest","老年组减青年组",dif[0],dif[1]),
        (500,"Three-group range","三组极差","Highest minus lowest","最高组减最低组",span[0],span[1]),
        (834,"Lowest specificity","最低组特异度","Minimum across all groups","每次重新找最低组",low[0],low[1])]):
        p.arrow(x,258,x,284,BLUE)
        p.text(x,307,en,zh,align="center",size=10.4,bold=True,width=300)
        p.text(x,336,body,cbody,align="center",size=8.6,c=MID,width=300)
        pct=lambda a: f"{a*100:+.1f}" if j==0 else f"{a*100:.1f}"
        spelling=lambda a: pct(a).replace("-","−") + ("%" if j==2 else p.pick(" pp"," 个百分点"))
        p.text(x,376,spelling(before)+"   →   "+spelling(after),align="center",size=9.1,bold=True,width=309)
        en1=["Change","Reduction","Gain"][j]; zh1=["有符号变化","极差缩小","最低值上升"][j]
        p.text(x,416, f"{en1}    {100*delta[j]:+.1f} pp",f"{zh1}   {100*delta[j]:.1f} 个百分点",
               align="center",bold=True,c=BLUE if j==0 else INK,size=9.65,width=312)
    for x in [333,667]:
        p.line(x,296,x,431)
    p.line(14,448,986,448)
    p.text(14,469,"Only the signed change met the Holm criterion. Changes use unrounded rates.   pp = percentage points.",
           "变化量用未取整的比例计算。三项比较中，只有两端的有符号变化通过了各自的 Holm 校正。",c=MID,width=970,size=8.7)
    return p


def main():
    index = ["# Study workflows / 研究流程图", "",
             "Each language has its own PDF for print, editable SVG and 300 dpi PNG.", "",
             "| Diagram | English | 中文 |", "|---|---|---|"]
    checks = {}
    for i,(name,label,fun) in enumerate([("cohorts","Cohort selection · 队列纳排",cohorts),
                        ("validation","Nested evaluation · 嵌套评估",validation),
                        ("disparity","Three contrasts · 三种差距指标",disparity)],1):
        links = []
        for lang in ("EN","ZH"):
            path = OUT / lang / f"flow{i:02d}_{name}_{lang}"
            checks[path.stem] = fun(lang).save(path)
            print(path.name, "OK")
            links.append(" · ".join(f"[{ext.upper()}]({lang}/{path.name}.{ext})" for ext in ["pdf","svg","png"]))
        index.append("| "+" | ".join([label,*links])+" |")
    (OUT/"README.md").write_text("\n".join(index)+"\n",encoding="utf-8")
    (Q/"audit").mkdir(exist_ok=True)
    (Q/"audit/workflow_checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
