/**
 * Build BME1323 8-minute English Presentation using /makeslides P2 + C1 + E1.
 * - Palette P2: navy-crimson (#1B365D, #B22222, #3B5998, #F5F5F5 bg, #FFFFFF cards, ZERO green/teal)
 * - Cover C1: center-banner
 * - Closing E1: qa-matrix (4-row stop-screen)
 * - 10 Main Slides (Option A) + 3 Hidden Backup Slides (B1–B3)
 * - Bilingual speaker notes parsed directly from deliverables/BME1323_8min_PPT大纲与讲稿_ZH.md
 */
const fs = require("fs");
const path = require("path");
let pptxgen;
try {
  pptxgen = require("pptxgenjs");
} catch (_) {
  pptxgen = require(
    process.env.PPTXGENJS_PATH ||
      "C:\\Users\\小草\\.gemini\\config\\skills\\makeslides\\engine-pptx\\node_modules\\pptxgenjs"
  );
}

const ROOT = path.resolve(__dirname, "..", "..");
const FIG_DIR = path.join(ROOT, "outputs", "paper_figures");
const OUTLINE_MD = path.join(ROOT, "deliverables", "presentation", "BME1323_8min_PPT大纲与讲稿_ZH.md");
const OUT_PPTX = path.join(ROOT, "deliverables", "presentation", "BME1323_Fairness_P2_C1_E1_EN.pptx");

// P2 navy-crimson (HEX without '#')
const C = {
  BG: "F5F5F5",
  CARD: "FFFFFF",
  BORDER: "E0E0E0",
  NAVY: "1B365D",
  NAVY_BG: "EEF2F7",
  SLATE: "3B5998",
  CRIMSON: "B22222",
  CRIMSON_BG: "FBEFEF",
  INK: "1A1F24",
  CHARCOAL: "263038",
  WHITE: "FFFFFF",
};

const RATIOS = {
  "Fig00_clinical_background.png": 7.7 / 4.45,
  "Fig01_cohorts.png": 2141 / 825,
  "Fig02_nested_cv.png": 2141 / 700,
  "Fig03_mainline_configurations.png": 2141 / 908,
  "Fig04_skinguard_pipeline.png": 2141 / 700,
  "Fig05_ddi_skin_sensitivity.png": 1046 / 575,
  "Fig06_ddi_skinguard_tradeoff.png": 1046 / 733,
  "Fig07_pad_age_specificity.png": 1046 / 666,
  "Fig08_pad_benign_spectrum.png": 1046 / 633,
  "Fig09_pad_10split_stability.png": 2141 / 658,
  "SuppA_clinical_samples.png": 1365 / 1470,
  "icon_skintone.png": 1,
  "icon_age.png": 1,
  "icon_limits.png": 1,
};

function fitImage(name, boxX, boxY, boxW, boxH) {
  const r = RATIOS[name];
  if (!r) throw new Error(`Missing aspect ratio for image: ${name}`);
  let w = boxW;
  let h = w / r;
  if (h > boxH) {
    h = boxH;
    w = h * r;
  }
  return {
    path: path.join(FIG_DIR, name),
    x: boxX + (boxW - w) / 2,
    y: boxY + (boxH - h) / 2,
    w,
    h,
  };
}

function parseNotes() {
  const md = fs.readFileSync(OUTLINE_MD, "utf8");
  const clean = (s) => s.replace(/`/g, "").replace(/\*\*/g, "");
  const notes = {};
  for (let i = 1; i <= 11; i++) {
    const re = new RegExp(`### P${i} ·[\\s\\S]*?\\*\\*中文讲稿\\*\\*\\s*([\\s\\S]*?)\\*\\*英文讲稿\\*\\*\\s*([\\s\\S]*?)\\*\\*提词卡\\*\\*：([^\\n]+)`);
    const m = md.match(re);
    if (!m) throw new Error(`Notes parse failed for P${i}`);
    const zh = clean(m[1].trim().replace(/\r\n/g, "\n"));
    const en = clean(m[2].trim().replace(/\r\n/g, "\n"));
    const cue = clean(m[3].trim());
    notes[`P${i}`] = `【中文讲稿】\n${zh}\n\n[English Script]\n${en}\n\n[Cue Card] ${cue}`;
  }
  for (const b of ["B1", "B2", "B3"]) {
    const re = new RegExp(`### ${b} ·[\\s\\S]*?- \\*\\*中文短答\\*\\*：([^\\n]+)\\s*- \\*\\*英文短答\\*\\*：([^\\n]+)`);
    const m = md.match(re);
    if (!m) throw new Error(`Notes parse failed for ${b}`);
    notes[b] = `【中文短答】\n${clean(m[1].trim())}\n\n[English Short Answer]\n${clean(m[2].trim())}`;
  }
  return notes;
}

function card(slide, x, y, w, h, fill = C.CARD, line = C.BORDER, linePt = 0.75) {
  slide.addShape("roundRect", {
    x, y, w, h,
    rectRadius: 0.08,
    fill: { color: fill },
    line: { color: line, pt: linePt },
  });
}

function accentTopCard(slide, x, y, w, h, accentColor) {
  card(slide, x, y, w, h, C.CARD, C.BORDER, 0.75);
  slide.addShape("rect", {
    x, y, w, h: 0.06,
    fill: { color: accentColor },
    line: { color: accentColor, pt: 0 },
  });
}

function addHeader(slide, title, tag, pageNum, totalMain = 11, isBackup = false) {
  slide.background = { color: C.BG };
  slide.addShape("rect", {
    x: 0.45, y: 0.28, w: 0.08, h: 0.46,
    fill: { color: isBackup ? C.CRIMSON : C.NAVY },
    line: { color: isBackup ? C.CRIMSON : C.NAVY, pt: 0 },
  });
  slide.addText(title, {
    x: 0.62, y: 0.22, w: 10.65, h: 0.56,
    fontFace: "Arial", fontSize: 22.5, bold: true, color: C.INK,
    valign: "middle", margin: 0, isTextBox: true,
  });
  // Right section pill
  slide.addShape("roundRect", {
    x: 11.42, y: 0.30, w: 1.46, h: 0.38,
    rectRadius: 0.14,
    fill: { color: isBackup ? C.CRIMSON_BG : C.NAVY_BG },
    line: { color: isBackup ? C.CRIMSON : C.NAVY, pt: 0.75 },
  });
  slide.addText(tag, {
    x: 11.42, y: 0.30, w: 1.46, h: 0.38,
    fontFace: "Arial", fontSize: 11.5, bold: true, color: isBackup ? C.CRIMSON : C.NAVY,
    align: "center", valign: "middle", margin: 0, isTextBox: true,
  });
  // Thin hairline below header
  slide.addShape("line", {
    x: 0.45, y: 0.86, w: 12.43, h: 0,
    line: { color: C.BORDER, pt: 0.9 },
  });
  // Clean footer
  slide.addText("Evaluating and Improving Skin Tone and Age Fairness at Fixed Clinical Thresholds", {
    x: 0.45, y: 7.06, w: 10.5, h: 0.28,
    fontFace: "Arial", fontSize: 11, color: C.CHARCOAL,
    margin: 0, isTextBox: true,
  });
  const pgText = isBackup ? `Backup ${pageNum}` : `${pageNum} / ${totalMain}`;
  slide.addText(pgText, {
    x: 11.3, y: 7.06, w: 1.58, h: 0.28,
    fontFace: "Arial", fontSize: 11, bold: true, color: C.NAVY,
    align: "right", margin: 0, isTextBox: true,
  });
}

function addBottomBar(slide, text, accentColor = C.NAVY) {
  slide.addShape("rect", {
    x: 0.45, y: 6.46, w: 12.43, h: 0.48,
    fill: { color: C.CARD },
    line: { color: C.BORDER, pt: 0.75 },
  });
  slide.addShape("rect", {
    x: 0.45, y: 6.46, w: 0.08, h: 0.48,
    fill: { color: accentColor },
    line: { color: accentColor, pt: 0 },
  });
  slide.addText(text, {
    x: 0.66, y: 6.46, w: 12.05, h: 0.48,
    fontFace: "Arial", fontSize: 14.5, bold: true, color: C.INK,
    valign: "middle", margin: 0, isTextBox: true,
  });
}

function addKpiRow(slide, x, y, w, num, label, color = C.NAVY, bg = null) {
  if (bg) {
    slide.addShape("roundRect", {
      x, y, w, h: 0.94,
      rectRadius: 0.06,
      fill: { color: bg },
      line: { color, pt: 0.9 },
    });
  }
  slide.addText(num, {
    x: x + 0.14, y: y + 0.06, w: w - 0.28, h: 0.46,
    fontFace: "Arial", fontSize: 22, bold: true, color,
    valign: "middle", margin: 0, isTextBox: true,
  });
  slide.addText(label, {
    x: x + 0.14, y: y + 0.50, w: w - 0.28, h: 0.38,
    fontFace: "Arial", fontSize: 12.5, color: C.CHARCOAL,
    valign: "top", margin: 0, isTextBox: true,
  });
}

function main() {
  const notes = parseNotes();
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "Evaluating and Improving Skin Tone and Age Fairness at Fixed Clinical Thresholds";
  pres.author = "Mengyao Dai";
  pres.subject = "BME1323 Medical Statistics and Data Analysis Final Project";

  // ===========================================================================
  // P1 · C1 Center-Banner Cover
  // ===========================================================================
  {
    const s = pres.addSlide();
    s.background = { color: C.BG };
    s.addText("SHANGHAITECH UNIVERSITY  ·  BME1323 FINAL PROJECT", {
      x: 0.8, y: 1.48, w: 11.73, h: 0.38,
      fontFace: "Arial", fontSize: 13.5, bold: true, charSpacing: 2, color: C.NAVY,
      align: "center", margin: 0, isTextBox: true,
    });
    s.addShape("rect", {
      x: 0, y: 2.04, w: 13.33, h: 2.66,
      fill: { color: C.NAVY },
      line: { color: C.NAVY, pt: 0 },
    });
    s.addShape("rect", {
      x: 0, y: 4.70, w: 13.33, h: 0.08,
      fill: { color: C.CRIMSON },
      line: { color: C.CRIMSON, pt: 0 },
    });
    s.addText("Evaluating and Improving Skin Tone and Age Fairness\nat Fixed Clinical Thresholds", {
      x: 0.55, y: 2.38, w: 12.23, h: 1.50,
      fontFace: "Arial", fontSize: 28, bold: true, color: C.WHITE,
      align: "center", valign: "middle", lineSpacingMultiple: 1.18, margin: 0, isTextBox: true,
    });
    s.addText("A Paired Statistical Study on DDI and PAD-UFES-20", {
      x: 0.8, y: 3.96, w: 11.73, h: 0.46,
      fontFace: "Arial", fontSize: 17, color: "DCE3EC",
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    // Dual-pill presenter strip
    s.addShape("roundRect", {
      x: 3.55, y: 5.26, w: 2.85, h: 0.56,
      rectRadius: 0.25,
      fill: { color: C.CARD },
      line: { color: C.NAVY, pt: 1.0 },
    });
    s.addText("Mengyao Dai", {
      x: 3.55, y: 5.26, w: 2.85, h: 0.56,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.NAVY,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    s.addShape("roundRect", {
      x: 6.60, y: 5.26, w: 3.18, h: 0.56,
      rectRadius: 0.25,
      fill: { color: C.CRIMSON },
      line: { color: C.CRIMSON, pt: 0 },
    });
    s.addText("December 30, 2026", {
      x: 6.60, y: 5.26, w: 3.18, h: 0.56,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.WHITE,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    s.addText("BME1323 Medical Statistics and Data Analysis  ·  Global Seed = 42", {
      x: 0.8, y: 6.32, w: 11.73, h: 0.34,
      fontFace: "Arial", fontSize: 12.5, color: C.CHARCOAL,
      align: "center", margin: 0, isTextBox: true,
    });
    s.addNotes(notes.P1);
  }

  // ===========================================================================
  // P2 · Background — Clinical Motivation and Prior Work (Fig00)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Background — Clinical Motivation and Prior Work", "Background", 2);

    // Left main card: Fig00_clinical_background.png
    card(s, 0.45, 1.04, 7.82, 5.24);
    s.addImage(fitImage("Fig00_clinical_background.png", 0.56, 1.48, 7.60, 4.38));

    // Right stacked cards: Clinical Stakes & Prior Work / Gap
    accentTopCard(s, 8.48, 1.04, 4.40, 2.54, C.CRIMSON);
    s.addText("Asymmetric Clinical Stakes", {
      x: 8.70, y: 1.24, w: 3.96, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Missed cancer: ", options: { bullet: true, bold: true, color: C.INK } },
      { text: "~1% of cases, >80% of deaths (ACS/SEER).", options: { color: C.INK, breakLine: true } },
      { text: "False alarms: ", options: { bullet: true, bold: true, color: C.INK } },
      { text: "~4% biopsy yield; SEK mimics cancer (Petty '19; Moscarella '21).", options: { color: C.INK, breakLine: true } },
      { text: "Triage reality: ", options: { bullet: true, bold: true, color: C.INK } },
      { text: "decisions rely on one fixed cutoff.", options: { color: C.INK } },
    ], {
      x: 8.70, y: 1.68, w: 3.96, h: 1.72,
      fontFace: "Arial", fontSize: 12.5, lineSpacingMultiple: 1.15, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true,
    });

    accentTopCard(s, 8.48, 3.74, 4.40, 2.54, C.NAVY);
    s.addText("Prior Work and Study Gap", {
      x: 8.70, y: 3.94, w: 3.96, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Skin tone: ", options: { bullet: true, bold: true, color: C.INK } },
      { text: "29–46 pp fixed-cutoff drops on DDI (Daneshjou '22).", options: { color: C.INK, breakLine: true } },
      { text: "Age: ", options: { bullet: true, bold: true, color: C.INK } },
      { text: "gaps on ISIC, HAM10000 & PAD (Abbasi '20; MEDFAIR '23; Khan '25).", options: { color: C.INK, breakLine: true } },
      { text: "Study gap: ", options: { bullet: true, bold: true, color: C.NAVY } },
      { text: "separate bias, lesion mix & power.", options: { color: C.INK } },
    ], {
      x: 8.70, y: 4.38, w: 3.96, h: 1.72,
      fontFace: "Arial", fontSize: 12.5, lineSpacingMultiple: 1.15, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true,
    });

    addBottomBar(s, "High pooled AUC hides fixed-threshold subgroup errors across both skin tone and age.", C.NAVY);
    s.addNotes(notes.P2);
  }

  // ===========================================================================
  // P3 · Clinical Risk & Dual-Track Design (Fig01 + Supp-A)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Datasets and Clinical Goals", "Datasets", 3);
    // Left top card: Fig01_cohorts
    card(s, 0.45, 1.04, 8.00, 3.44);
    s.addImage(fitImage("Fig01_cohorts.png", 0.58, 1.16, 7.74, 3.20));
    // Left bottom: 2 clean track cards (no analysis unit here; units appear on P3)
    accentTopCard(s, 0.45, 4.66, 3.90, 1.62, C.NAVY);
    s.addText("DDI Dataset (Skin Tone)", {
      x: 0.65, y: 4.82, w: 3.55, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "651 clinical photos · 3 skin tones", options: { bullet: true, breakLine: true } },
      { text: "Goal: sensitivity ↑ (catch cancers)", options: { bullet: true, breakLine: true } },
      { text: "Unit: image-level (no patient ID)", options: { bullet: true } },
    ], {
      x: 0.65, y: 5.24, w: 3.55, h: 0.96,
      fontFace: "Arial", fontSize: 14, color: C.INK, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true,
    });

    accentTopCard(s, 4.55, 4.66, 3.90, 1.62, C.CRIMSON);
    s.addText("PAD-UFES-20 Dataset (Age)", {
      x: 4.75, y: 4.82, w: 3.55, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "1,224 lesions · 3 age groups", options: { bullet: true, breakLine: true } },
      { text: "Goal: specificity ↑ (fewer FPs)", options: { bullet: true, breakLine: true } },
      { text: "Unit: patient-level (grouped folds)", options: { bullet: true } },
    ], {
      x: 4.75, y: 5.24, w: 3.55, h: 0.96,
      fontFace: "Arial", fontSize: 14, color: C.INK, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true,
    });

    // Right card: Supp-A 2x2 real clinical photos
    card(s, 8.65, 1.04, 4.23, 5.24);
    s.addImage(fitImage("SuppA_clinical_samples.png", 8.80, 1.24, 3.93, 4.65));
    s.addText("De-identified public samples · Daneshjou et al. 2022; Pacheco et al. 2020", {
      x: 8.75, y: 5.93, w: 4.03, h: 0.28,
      fontFace: "Arial", fontSize: 11, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    addBottomBar(s, "Two public cohorts with distinct units and targets: image-level sensitivity on DDI, patient-level specificity on PAD.");
    s.addNotes(notes.P3);
  }

  // ===========================================================================
  // P3 · Nested 5x4 CV & Statistical Toolkit (Fig02)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Methods — Validation and Statistical Tests", "Methods", 4);
    card(s, 0.45, 1.04, 12.43, 3.82);
    s.addImage(fitImage("Fig02_nested_cv.png", 0.72, 1.18, 11.89, 3.54));

    const items = [
      { title: "1. Unit Alignment", color: C.NAVY, lines: ["DDI: image-level splits", "PAD: grouped outer & inner", "Mean lesion prob. at test"] },
      { title: "2. Locked Operating Point", color: C.CRIMSON, lines: ["No tuning on outer test folds", "Lowest benign score ≥ 80% Sp", "Outer Sp near 80% target"] },
      { title: "3. Course Statistical Toolkit", color: C.NAVY, lines: ["50,000 bootstrap 95% CIs", "Exact McNemar & Fisher", "Holm-Bonferroni & power"] },
    ];
    items.forEach((it, idx) => {
      const cx = 0.45 + idx * 4.22;
      accentTopCard(s, cx, 5.04, 3.99, 1.72, it.color);
      s.addText(it.title, {
        x: cx + 0.20, y: 5.20, w: 3.59, h: 0.34,
        fontFace: "Arial", fontSize: 15.5, bold: true, color: it.color, margin: 0, isTextBox: true,
      });
      s.addText(it.lines.map((ln, i) => ({ text: ln, options: { bullet: true, breakLine: i < it.lines.length - 1 } })), {
        x: cx + 0.20, y: 5.58, w: 3.64, h: 1.05,
        fontFace: "Arial", fontSize: 15, color: C.INK, paraSpaceAfter: 5, margin: 0, isTextBox: true,
      });
    });
    s.addNotes(notes.P4);
  }

  // ===========================================================================
  // P5 · Model Progression (Fig03)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Methods — Models and Feature Setup", "Methods", 5);
    card(s, 0.45, 1.04, 12.43, 5.22);
    s.addImage(fitImage("Fig03_mainline_configurations.png", 0.65, 1.22, 12.03, 4.86));
    addBottomBar(s, "Freezing pretrained ResNet-50 and ViT-B/16 controls capacity and avoids overfitting on ~1,000-case cohorts.");
    s.addNotes(notes.P5);
  }

  // ===========================================================================
  // P6 · Track A: DDI Skin-Tone Sensitivity (Fig05 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Skin-Tone Fairness — Mainline Models", "Skin Tone", 6);
    card(s, 0.45, 1.06, 8.20, 5.18);
    s.addImage(fitImage("Fig05_ddi_skin_sensitivity.png", 0.65, 1.32, 7.80, 4.46));
    s.addText("95% stratified image-level bootstrap CIs · FST I–II (n = 45) vs. FST V–VI (n = 48 malignant)", {
      x: 0.65, y: 5.84, w: 7.80, h: 0.30,
      fontFace: "Arial", fontSize: 11.5, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    // Right KPI summary card (3 clean blocks aligned 1-to-1 with left plot)
    accentTopCard(s, 8.88, 1.06, 4.00, 5.18, C.NAVY);
    s.addText("Key Evidence (3-Group Se ↑)", {
      x: 9.10, y: 1.28, w: 3.56, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    addKpiRow(s, 9.08, 1.88, 3.60, "M4a: 60 / 47 / 65%", "AUC 0.737 (M1: 0.599) · Range 18.0 pp", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 3.22, 3.60, "M4b: 53 / 49 / 48%", "AUC 0.708 · Range 5.4 pp · Se 50.0%", C.NAVY, null);
    addKpiRow(s, 9.08, 4.56, 3.60, "28.6 pp MDE", "45 vs 48 cancers: 80% power limit", C.CRIMSON, C.CRIMSON_BG);

    addBottomBar(s, "Deep features cut missed cancers sharply, yet overall Se stays 50–55% (M4a dips to 46.6% on FST III–IV) → P7.", C.NAVY);
    s.addNotes(notes.P6);
  }

  // ===========================================================================
  // P7 · DDI Extension — Staged Review Tradeoffs (SINGLE main Fig06 + 3-step bar + 3-row table)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Skin-Tone Fairness — SkinGuard Workflow", "Skin Tone", 7);
    // Protocol isolation strip
    s.addShape("roundRect", {
      x: 0.45, y: 0.98, w: 12.43, h: 0.36,
      rectRadius: 0.05,
      fill: { color: "E9ECEF" },
      line: { color: C.CHARCOAL, pt: 0.6 },
    });
    s.addText("Skin-Tone Extension · Single 5-fold with FairCal (FC) ablation (*retrospective)", {
      x: 0.60, y: 0.98, w: 12.13, h: 0.36,
      fontFace: "Arial", fontSize: 11.5, bold: true, color: C.CHARCOAL,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });

    // Clean horizontal 3-step progressive pipeline strip (NO Stage numbers, NO FairCal)
    const steps = [
      { label: "VisFusion", sub: "ResNet+ViT fusion · strict 5-fold, no API", fc: C.NAVY_BG, ec: C.NAVY, tc: C.NAVY },
      { label: "SkinGuard P0*", sub: "+ kNN & VLM w/ cards · 240 gray-zone cases", fc: C.CRIMSON_BG, ec: C.CRIMSON, tc: C.CRIMSON },
      { label: "SkinGuard P2*", sub: "BiomedCLIP + PAD ref · 633 auto, 18 handoff", fc: C.CRIMSON_BG, ec: C.CRIMSON, tc: C.CRIMSON },
    ];
    steps.forEach((st, idx) => {
      const sx = 0.45 + idx * 4.28;
      const sw = 3.87;
      s.addShape("roundRect", {
        x: sx, y: 1.48, w: sw, h: 0.72,
        rectRadius: 0.08,
        fill: { color: st.fc },
        line: { color: st.ec, pt: 1.0 },
      });
      s.addText(st.label, {
        x: sx + 0.14, y: 1.54, w: sw - 0.28, h: 0.30,
        fontFace: "Arial", fontSize: 13.5, bold: true, color: st.tc,
        align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(st.sub, {
        x: sx + 0.14, y: 1.85, w: sw - 0.28, h: 0.26,
        fontFace: "Arial", fontSize: 11.5, color: C.INK,
        align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      if (idx < 2) {
        s.addText("→", {
          x: sx + sw + 0.02, y: 1.58, w: 0.37, h: 0.50,
          fontFace: "Arial", fontSize: 20, bold: true, color: C.CHARCOAL,
          align: "center", valign: "middle", margin: 0, isTextBox: true,
        });
      }
    });

    // Bottom-left SINGLE main figure Fig06
    card(s, 0.45, 2.38, 6.20, 3.86);
    s.addImage(fitImage("Fig06_ddi_skinguard_tradeoff.png", 0.65, 2.48, 5.80, 3.66));

    // Bottom-right clean 3-row English comparison table with Acc ↑, ↑/↓ arrows & 3-group Se
    const th = { fill: { color: C.NAVY }, color: C.WHITE, bold: true, fontSize: 11.5, fontFace: "Arial", align: "center", valign: "middle" };
    const td = (txt, bg, color = C.INK, bold = false, align = "center") => ({
      text: txt,
      options: { fill: { color: bg }, color, bold, fontSize: 11.5, fontFace: "Arial", align, valign: "middle" },
    });
    s.addTable([
      [
        { text: "Method", options: { ...th, align: "left" } },
        { text: "AUC ↑", options: th },
        { text: "Acc ↑", options: th },
        { text: "Se ↑", options: th },
        { text: "3-Group Se ↑", options: th },
        { text: "Range ↓", options: th },
      ],
      [td("VisFusion+FC", C.CARD, C.NAVY, true, "left"), td("0.740", C.CARD), td("77.6%", C.CARD), td("49.4%", C.CARD), td("55.6 / 46.6 / 47.9%", C.CARD), td("9.0 pp", C.CARD, C.NAVY, true)],
      [td("P0 + FC*", C.BG, C.INK, true, "left"), td("0.765", C.BG, C.NAVY, true), td("76.5%", C.BG), td("51.8%", C.BG), td("60.0 / 50.7 / 45.8%", C.BG), td("14.2 pp", C.BG)],
      [td("P2 + FC*", C.CARD, C.CRIMSON, true, "left"), td("0.753", C.CARD, C.CRIMSON), td("80.3%", C.CARD, C.CRIMSON, true), td("57.2%", C.CARD, C.CRIMSON, true), td("62.2 / 57.5 / 52.1%", C.CARD, C.CRIMSON, true), td("10.1 pp", C.CARD)],
    ], {
      x: 6.88, y: 2.52, w: 6.00, h: 2.48,
      colW: [1.28, 0.68, 0.72, 0.68, 1.84, 0.80],
      rowH: [0.56, 0.64, 0.64, 0.64],
      border: { type: "solid", pt: 0.75, color: C.BORDER },
      margin: [5, 4, 5, 4],
    });

    // Single concise note card below table
    accentTopCard(s, 6.88, 5.20, 6.00, 1.04, C.CRIMSON);
    s.addText([
      { text: "Strict gain: +20 cases vs ResNet+FC (p = 0.014). ", options: { bold: true, color: C.NAVY } },
      { text: "P2 Acc = 80.3% (auto-exit 80.6%), yet mixed scores drop pooled AUC −0.012.", options: { color: C.INK } },
    ], {
      x: 7.08, y: 5.36, w: 5.60, h: 0.76,
      fontFace: "Arial", fontSize: 13.5, valign: "middle", lineSpacingMultiple: 1.2, margin: 0, isTextBox: true,
    });

    addBottomBar(s, "*P0 and P2 use cross-fold pooled weights and OOF gray-zone width; external validation is required.", C.CRIMSON);
    s.addNotes(notes.P7);
  }

  // ===========================================================================
  // P8 · Track B: PAD Age Specificity (Fig07 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Age Fairness — Specificity Gap", "Age", 8);
    card(s, 0.45, 1.06, 8.20, 5.18);
    s.addImage(fitImage("Fig07_pad_age_specificity.png", 0.65, 1.24, 7.80, 4.54));
    s.addText("Top 3 rows: base models · Bottom 2 rows: final interventions (see P10)", {
      x: 0.65, y: 5.84, w: 7.80, h: 0.30,
      fontFace: "Arial", fontSize: 11.5, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    accentTopCard(s, 8.88, 1.06, 4.00, 5.18, C.CRIMSON);
    s.addText("Benign Specificity ↑ (↑ = Fewer FPs)", {
      x: 9.06, y: 1.28, w: 3.64, h: 0.34,
      fontFace: "Arial", fontSize: 14, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    addKpiRow(s, 9.08, 1.88, 3.60, "AUC 0.919 / 0.954", "M4a / M4b overall ranking (M1: 0.860)", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 3.22, 3.60, "−15.0 / −13.4 pp", "≥65: 72.2% vs <50: 87.2 / 85.6% (pH<0.05)", C.CRIMSON, C.CRIMSON_BG);
    addKpiRow(s, 9.08, 4.56, 3.60, "Two Fixes → P10", "Bottom 2 rows lift ≥65 Sp (76.5% / 81.7%)", C.NAVY, null);

    addBottomBar(s, "High overall AUC hides a 13–15 pp age specificity gap (pH < 0.05); P9 explains why, P10 tests two fixes.", C.NAVY);
    s.addNotes(notes.P8);
  }

  // ===========================================================================
  // P8 · Track B Mechanism: Spectrum & Age Shortcut (Fig08 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Age Fairness — Diagnosis Mix and Age Shortcut", "Age", 9);
    card(s, 0.45, 1.06, 8.20, 5.18);
    s.addImage(fitImage("Fig08_pad_benign_spectrum.png", 0.65, 1.24, 7.80, 4.54));
    s.addText("Benign lesions in PAD-UFES-20 age cohort (n = 404 lesions from 349 patients)", {
      x: 0.65, y: 5.84, w: 7.80, h: 0.30,
      fontFace: "Arial", fontSize: 11.5, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    accentTopCard(s, 8.88, 1.06, 4.00, 5.18, C.NAVY);
    s.addText("Confounding & Shortcut Audit", {
      x: 9.10, y: 1.26, w: 3.56, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    addKpiRow(s, 9.08, 1.72, 3.60, "10 → 61 → 95% SEK", "Sp drops 87.2 → 77.1 → 72.2% (M4a)", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 2.82, 3.60, "50–64: NEV vs SEK", "No sig. diff in M4a & M4b (p > 0.35)", C.NAVY, null);
    addKpiRow(s, 9.08, 3.82, 3.60, "AUC = 0.706", "Age-only D1 (78% older malignant)", C.CHARCOAL, null);
    addKpiRow(s, 9.08, 4.92, 3.60, "−25.2 pp Gap", "M4a + Age (+0.007 AUC, pH < 0.001)", C.CRIMSON, C.CRIMSON_BG);

    addBottomBar(s, "50–64 confirms multiple drivers beyond diagnosis mix; adding age directly widens the gap to ~−25 pp.", C.CRIMSON);
    s.addNotes(notes.P9);
  }

  // ===========================================================================
  // P10 · Track B Interventions & 10-Split Stability (Fig09)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Age Fairness — Two Mitigation Methods", "Age", 10);
    card(s, 0.45, 1.04, 12.43, 3.92);
    s.addText("Each dot = Modified − Original Backbone  (Above 0 = Better than unmodified base)", {
      x: 0.65, y: 1.10, w: 12.03, h: 0.28,
      fontFace: "Arial", fontSize: 12.5, bold: true, color: C.NAVY, align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    s.addImage(fitImage("Fig09_pad_10split_stability.png", 0.65, 1.38, 12.03, 3.48));

    // Bottom 2 clean side-by-side comparison cards highlighting ≥65 Sp ↑ gains
    accentTopCard(s, 0.45, 5.14, 6.08, 1.76, C.NAVY);
    s.addText("M2 + M4a · Recommended (AUC ↑)", {
      x: 0.68, y: 5.30, w: 5.62, h: 0.34,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "≥65 Sp ↑: ", options: { bullet: true, color: C.INK } },
      { text: "72.2 → 76.5% (+4.3 pp)", options: { bold: true, color: C.CRIMSON } },
      { text: " · <50: 87.2 → 86.1%", options: { color: C.CHARCOAL, breakLine: true } },
      { text: "AUC ↑: ", options: { bullet: true, color: C.INK } },
      { text: "0.919 → 0.942 (+0.023, 10/10 splits)", options: { bold: true, color: C.NAVY, breakLine: true } },
      { text: "Range ↓: ", options: { bullet: true, color: C.INK } },
      { text: "15.0 → 10.0 pp (9/10)", options: { bold: true, color: C.NAVY } },
      { text: " · No age input", options: { color: C.CHARCOAL } },
    ], {
      x: 0.68, y: 5.70, w: 5.72, h: 1.10,
      fontFace: "Arial", fontSize: 13.5, paraSpaceAfter: 6, margin: 0, isTextBox: true,
    });

    accentTopCard(s, 6.80, 5.14, 6.08, 1.76, C.CRIMSON);
    s.addText("M4b + Group DRO · Recommended (Fairness ↑)", {
      x: 7.03, y: 5.30, w: 5.62, h: 0.34,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "≥65 Sp ↑: ", options: { bullet: true, color: C.INK } },
      { text: "72.2 → 81.7% (+9.5 pp)", options: { bold: true, color: C.CRIMSON } },
      { text: " · <50: 85.6 → 82.8%", options: { color: C.CHARCOAL, breakLine: true } },
      { text: "Range ↓: ", options: { bullet: true, color: C.INK } },
      { text: "13.4 → 3.0 pp (−3.6 to −10.4 pp, 10/10)", options: { bold: true, color: C.CRIMSON, breakLine: true } },
      { text: "AUC: 0.954 → 0.946 (−0.008, 10/10)", options: { bullet: true, color: C.CHARCOAL } },
    ], {
      x: 7.03, y: 5.70, w: 5.72, h: 1.10,
      fontFace: "Arial", fontSize: 13.5, paraSpaceAfter: 6, margin: 0, isTextBox: true,
    });
    s.addNotes(notes.P10);
  }

  // ===========================================================================
  // P11 · Final Closing Slide — Summary, Limitations, and Q&A (Option A)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Summary and Limitations", "Summary", 11, 11);

    const cards = [
      {
        icon: "icon_skintone.png",
        title: "Skin Tone Fairness",
        sub: "Malignant sensitivity ↑",
        accent: C.NAVY,
        tint: C.NAVY_BG,
        pill: "Range: 14.2 → 10.1 pp (P2 + FC*)",
        bullets: [
          "Deep features cut dark-skin misses",
          "SkinGuard P2+FC* narrows skin-tone gap",
          "Larger malignant samples needed",
        ],
      },
      {
        icon: "icon_age.png",
        title: "Age Fairness",
        sub: "Benign specificity ↑",
        accent: C.NAVY,
        tint: C.NAVY_BG,
        pill: "Range: 13.4 → 3.0 pp (Group DRO)",
        bullets: [
          "High AUC hides older benign false alarms",
          "SEK shift & age appearance drive the gap",
          "Fusion & DRO trade off AUC vs. fairness",
        ],
      },
      {
        icon: "icon_limits.png",
        title: "Limitations & Next Steps",
        sub: "Scope & future validation",
        accent: C.CRIMSON,
        tint: C.CRIMSON_BG,
        pill: "External Clinical Validation",
        bullets: [
          "Single-center data & small subgroups",
          "P0/P2* need independent external test",
          "Include ACK & real clinical cost cutoffs",
        ],
      },
    ];

    cards.forEach((cd, idx) => {
      const cx = 0.45 + idx * 4.22;
      accentTopCard(s, cx, 1.16, 3.99, 4.52, cd.accent);
      // Left icon + right title/subtitle
      s.addImage(fitImage(cd.icon, cx + 0.22, 1.38, 0.60, 0.60));
      s.addText(cd.title, {
        x: cx + 0.94, y: 1.39, w: 2.86, h: 0.34,
        fontFace: "Arial", fontSize: 16.5, bold: true, color: cd.accent,
        valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(cd.sub, {
        x: cx + 0.94, y: 1.73, w: 2.86, h: 0.24,
        fontFace: "Arial", fontSize: 12.5, color: C.CHARCOAL,
        valign: "middle", margin: 0, isTextBox: true,
      });
      // Highlighted KPI pill
      s.addShape("roundRect", {
        x: cx + 0.22, y: 2.18, w: 3.55, h: 0.62,
        rectRadius: 0.08,
        fill: { color: cd.tint },
        line: { color: cd.accent, pt: 0.9 },
      });
      s.addText(cd.pill, {
        x: cx + 0.28, y: 2.18, w: 3.43, h: 0.62,
        fontFace: "Arial", fontSize: 13, bold: true, color: cd.accent,
        align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      // 3 scannable bullets with generous spacing
      s.addText(
        cd.bullets.map((b, j) => ({
          text: b,
          options: { bullet: true, breakLine: j < cd.bullets.length - 1 },
        })),
        {
          x: cx + 0.24, y: 3.04, w: 3.51, h: 2.38,
          fontFace: "Arial", fontSize: 14, color: C.INK,
          lineSpacingMultiple: 1.24, paraSpaceAfter: 16,
          valign: "top", margin: 0, isTextBox: true,
        }
      );
    });

    // Plain-English * footnote bar (no OOF jargon)
    s.addShape("rect", {
      x: 0.45, y: 5.84, w: 12.43, h: 0.40,
      fill: { color: C.CARD },
      line: { color: C.BORDER, pt: 0.75 },
    });
    s.addShape("rect", {
      x: 0.45, y: 5.84, w: 0.08, h: 0.40,
      fill: { color: C.CRIMSON },
      line: { color: C.CRIMSON, pt: 0 },
    });
    s.addText("*P0 and P2 tune fusion weights and gray-zone width across all 5 folds; external validation is needed.", {
      x: 0.66, y: 5.84, w: 12.05, h: 0.40,
      fontFace: "Arial", fontSize: 12.5, bold: true, color: C.CHARCOAL,
      valign: "middle", margin: 0, isTextBox: true,
    });

    // Prominent centered Questions & Discussion
    s.addText("Questions & Discussion", {
      x: 0.45, y: 6.38, w: 12.43, h: 0.42,
      fontFace: "Arial", fontSize: 17, bold: true, color: C.NAVY,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });
    s.addNotes(notes.P11);
  }

  // ===========================================================================
  // Hidden Backup Slides: B1, B2, B3
  // ===========================================================================
  // B1 · 6 Threshold Rules
  {
    const s = pres.addSlide();
    s.hidden = true;
    addHeader(s, "Age disparity persists across six threshold rules on PAD", "Backup B1", "B1", 11, true);
    const rules = [
      ["Spec ≥ 80% (Primary)", "Lowest inner benign score reaching specificity ≥ 80%", "Older benign Sp lower (−15.0 pp)"],
      ["Sens ≥ 80%", "Highest specificity with sensitivity ≥ 80%", "Same directional age gap"],
      ["Accuracy target", "Nearest inner accuracy target (0.75 PAD / 0.70 DDI)", "Same directional age gap"],
      ["Fixed τ = 0.50", "Unadjusted default probability cutoff", "Same directional age gap"],
      ["Max Youden / Aligned", "Youden index maximization & J-aligned cutoffs", "Same directional age gap"],
    ];
    const hdr = { fill: { color: C.NAVY }, color: C.WHITE, bold: true, fontSize: 15, fontFace: "Arial", valign: "middle" };
    const rows = [
      [{ text: "Threshold Rule", options: hdr }, { text: "Definition (Inner Val Only)", options: hdr }, { text: "Direction Check", options: hdr }],
      ...rules.map((r, i) => {
        const bg = i % 2 === 0 ? C.CARD : C.BG;
        return r.map((txt, j) => ({
          text: txt,
          options: { fill: { color: bg }, color: j === 0 ? C.NAVY : C.INK, bold: j === 0, fontSize: 15, fontFace: "Arial", valign: "middle" },
        }));
      }),
    ];
    s.addTable(rows, {
      x: 0.45, y: 1.38, w: 12.43, h: 4.50,
      colW: [3.10, 5.53, 3.80],
      rowH: [0.68, 0.76, 0.76, 0.76, 0.76, 0.78],
      border: { type: "solid", pt: 0.75, color: C.BORDER },
      margin: [8, 12, 8, 12],
    });
    addBottomBar(s, "Primary conclusions do not depend on a single handpicked threshold rule.", C.CRIMSON);
    s.addNotes(notes.B1);
  }

  // B2 · Group DRO vs Fixed Equal-Weight Control
  {
    const s = pres.addSlide();
    s.hidden = true;
    addHeader(s, "Fixed equal subgroup weighting explains part of the Group DRO gain", "Backup B2", "B2", 11, true);
    const hdr = { fill: { color: C.NAVY }, color: C.WHITE, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" };
    const rows = [
      [{ text: "Comparison (PAD-UFES-20)", options: hdr }, { text: "Signed Gap Shift", options: hdr }, { text: "Holm pH", options: hdr }, { text: "Interpretation", options: hdr }],
      [
        { text: "M4b+Group DRO vs. M4b", options: { fill: { color: C.CARD }, color: C.NAVY, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" } },
        { text: "+12.34 pp", options: { fill: { color: C.CARD }, color: C.CRIMSON, bold: true, fontSize: 16, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "0.0014", options: { fill: { color: C.CARD }, color: C.INK, bold: true, fontSize: 15.5, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "Strong narrowing vs. standard LR", options: { fill: { color: C.CARD }, color: C.INK, fontSize: 15, fontFace: "Arial", valign: "middle" } },
      ],
      [
        { text: "M4b+Group DRO vs. fixed 1/6", options: { fill: { color: C.BG }, color: C.NAVY, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" } },
        { text: "+4.03 pp", options: { fill: { color: C.BG }, color: C.INK, bold: true, fontSize: 16, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "0.113", options: { fill: { color: C.BG }, color: C.INK, fontSize: 15.5, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "Equal weights drive part of gain", options: { fill: { color: C.BG }, color: C.INK, fontSize: 15, fontFace: "Arial", valign: "middle" } },
      ],
    ];
    s.addTable(rows, {
      x: 0.45, y: 1.56, w: 12.43, h: 2.86,
      colW: [3.65, 2.20, 1.55, 5.03],
      rowH: [0.76, 1.05, 1.05],
      border: { type: "solid", pt: 0.75, color: C.BORDER },
      margin: [8, 12, 8, 12],
    });
    accentTopCard(s, 0.45, 4.78, 12.43, 1.46, C.CRIMSON);
    s.addText("Optimization Details (Aligned with Implementation)", {
      x: 0.70, y: 4.94, w: 11.9, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText("300 full-batch Adam steps (lr = 0.015), L2 penalty on weights w only (not bias b). Inner selection minimizes 0.5 × (overall log-loss + worst-subgroup log-loss). Brier shifts slightly from 0.077 (M4b) to 0.084 (Group DRO).", {
      x: 0.70, y: 5.34, w: 11.9, h: 0.76,
      fontFace: "Arial", fontSize: 15, color: C.INK, lineSpacingMultiple: 1.25, margin: 0, isTextBox: true,
    });
    s.addNotes(notes.B2);
  }

  // B3 · SkinGuard 80,510-Pair AUC Decomposition
  {
    const s = pres.addSlide();
    s.hidden = true;
    addHeader(s, "Cross-stage probability mixing explains the P2 AUC drop", "Backup B3", "B3", 11, true);
    const hdr = { fill: { color: C.NAVY }, color: C.WHITE, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" };
    const rows = [
      [{ text: "Positive–Negative Pair Type", options: hdr }, { text: "Pair Count", options: hdr }, { text: "Net Ordering Change", options: hdr }, { text: "Effect on AUC", options: hdr }],
      [
        { text: "Neither image reviewed", options: { fill: { color: C.CARD }, color: C.NAVY, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" } },
        { text: "30,240", options: { fill: { color: C.CARD }, color: C.INK, fontSize: 15.5, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "0", options: { fill: { color: C.CARD }, color: C.INK, bold: true, fontSize: 16, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "Scores unchanged", options: { fill: { color: C.CARD }, color: C.INK, fontSize: 15, fontFace: "Arial", valign: "middle" } },
      ],
      [
        { text: "Both images reviewed", options: { fill: { color: C.BG }, color: C.NAVY, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" } },
        { text: "11,900", options: { fill: { color: C.BG }, color: C.INK, fontSize: 15.5, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "+928", options: { fill: { color: C.BG }, color: C.NAVY, bold: true, fontSize: 16, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "Review improves ranking inside gray zone", options: { fill: { color: C.BG }, color: C.INK, fontSize: 15, fontFace: "Arial", valign: "middle" } },
      ],
      [
        { text: "One reviewed, one exited early", options: { fill: { color: C.CARD }, color: C.CRIMSON, bold: true, fontSize: 15.5, fontFace: "Arial", valign: "middle" } },
        { text: "38,370", options: { fill: { color: C.CARD }, color: C.INK, fontSize: 15.5, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "−1,878", options: { fill: { color: C.CARD }, color: C.CRIMSON, bold: true, fontSize: 16, fontFace: "Arial", align: "center", valign: "middle" } },
        { text: "Drives pooled AUC 0.765 → 0.753", options: { fill: { color: C.CARD }, color: C.CRIMSON, fontSize: 15, fontFace: "Arial", valign: "middle" } },
      ],
    ];
    s.addTable(rows, {
      x: 0.45, y: 1.56, w: 12.43, h: 3.60,
      colW: [3.65, 1.85, 2.30, 4.63],
      rowH: [0.75, 0.95, 0.95, 0.95],
      border: { type: "solid", pt: 0.75, color: C.BORDER },
      margin: [8, 12, 8, 12],
    });
    addBottomBar(s, "Total pairs = 166 × 485 = 80,510 (net −950 = −0.0118 AUC). 38 of 411 direct-exit cases were missed cancers.", C.CRIMSON);
    s.addNotes(notes.B3);
  }

  fs.mkdirSync(path.dirname(OUT_PPTX), { recursive: true });
  pres.writeFile({ fileName: OUT_PPTX }).then(() => {
    console.log("WROTE:", OUT_PPTX, `(${fs.statSync(OUT_PPTX).size} bytes)`);
  });
}

main();
