/**
 * Build BME1323 8-minute English Presentation using /makeslides P2 + C1 + E1.
 * - Palette P2: navy-crimson (#1B365D, #B22222, #3B5998, #F5F5F5 bg, #FFFFFF cards, ZERO green/teal)
 * - Cover C1: center-banner
 * - Closing E1: qa-matrix (4-row stop-screen)
 * - 11 Main Slides + 3 Hidden Backup Slides (B1–B3)
 * - Bilingual speaker notes parsed directly from deliverables/BME1323_8min_PPT大纲与讲稿_ZH.md
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("C:\\Users\\小草\\.gemini\\config\\skills\\makeslides\\engine-pptx\\node_modules\\pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG_DIR = path.join(ROOT, "outputs", "paper_figures");
const OUTLINE_MD = path.join(ROOT, "deliverables", "BME1323_8min_PPT大纲与讲稿_ZH.md");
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
};

function fitImage(name, boxX, boxY, boxW, boxH) {
  const r = RATIOS[name];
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
  const notes = {};
  for (let i = 1; i <= 11; i++) {
    const re = new RegExp(`### P${i} ·[\\s\\S]*?\\*\\*中文讲稿\\*\\*\\s*([\\s\\S]*?)\\*\\*英文讲稿\\*\\*\\s*([\\s\\S]*?)\\*\\*提词卡\\*\\*：([^\\n]+)`);
    const m = md.match(re);
    if (!m) throw new Error(`Notes parse failed for P${i}`);
    const zh = m[1].trim().replace(/\r\n/g, "\n");
    const en = m[2].trim().replace(/\r\n/g, "\n");
    const cue = m[3].trim();
    notes[`P${i}`] = `【中文讲稿】\n${zh}\n\n[English Script]\n${en}\n\n[Cue Card] ${cue}`;
  }
  for (const b of ["B1", "B2", "B3"]) {
    const re = new RegExp(`### ${b} ·[\\s\\S]*?- \\*\\*中文短答\\*\\*：([^\\n]+)\\s*- \\*\\*英文短答\\*\\*：([^\\n]+)`);
    const m = md.match(re);
    if (!m) throw new Error(`Notes parse failed for ${b}`);
    notes[b] = `【中文短答】\n${m[1].trim()}\n\n[English Short Answer]\n${m[2].trim()}`;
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
  slide.addText("Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds", {
    x: 0.45, y: 7.06, w: 8.5, h: 0.28,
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
  pres.title = "Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds";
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
    s.addText("Auditing Skin-Tone and Age Errors\nat Fixed Clinical Thresholds", {
      x: 0.8, y: 2.38, w: 11.73, h: 1.50,
      fontFace: "Arial", fontSize: 34, bold: true, color: C.WHITE,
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
  // P2 · Clinical Risk & Dual-Track Design (Fig01 + Supp-A)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Clinical Motivation and Two Study Datasets", "Design", 2);
    // Left top card: Fig01_cohorts
    card(s, 0.45, 1.04, 8.00, 3.44);
    s.addImage(fitImage("Fig01_cohorts.png", 0.58, 1.16, 7.74, 3.20));
    // Left bottom: 2 clean track cards (plain accessible English)
    accentTopCard(s, 0.45, 4.66, 3.90, 1.62, C.NAVY);
    s.addText("DDI Dataset (Skin Tone)", {
      x: 0.65, y: 4.82, w: 3.50, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "By image (no patient IDs)", options: { bullet: true, breakLine: true } },
      { text: "Focus: don't miss cancers", options: { bullet: true, breakLine: true } },
      { text: "Metric: sensitivity (166 cancers)", options: { bullet: true } },
    ], {
      x: 0.65, y: 5.20, w: 3.55, h: 0.96,
      fontFace: "Arial", fontSize: 15, color: C.INK, paraSpaceAfter: 5, margin: 0, isTextBox: true,
    });

    accentTopCard(s, 4.55, 4.66, 3.90, 1.62, C.CRIMSON);
    s.addText("PAD-UFES-20 Dataset (Age)", {
      x: 4.75, y: 4.82, w: 3.50, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "By patient (961 pts, 1,224 lesions)", options: { bullet: true, breakLine: true } },
      { text: "Focus: avoid false alarms", options: { bullet: true, breakLine: true } },
      { text: "Metric: specificity (404 benign)", options: { bullet: true } },
    ], {
      x: 4.75, y: 5.20, w: 3.55, h: 0.96,
      fontFace: "Arial", fontSize: 15, color: C.INK, paraSpaceAfter: 5, margin: 0, isTextBox: true,
    });

    // Right card: Supp-A 2x2 real clinical photos
    card(s, 8.65, 1.04, 4.23, 5.24);
    s.addImage(fitImage("SuppA_clinical_samples.png", 8.80, 1.24, 3.93, 4.65));
    s.addText("De-identified public samples · Daneshjou et al. 2022; Pacheco et al. 2020", {
      x: 8.75, y: 5.93, w: 4.03, h: 0.28,
      fontFace: "Arial", fontSize: 11, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    addBottomBar(s, "Two separate datasets match each clinical risk: DDI by image, PAD-UFES-20 by patient.");
    s.addNotes(notes.P2);
  }

  // ===========================================================================
  // P3 · Nested 5x4 CV & Statistical Toolkit (Fig02)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Leak-Free Validation and Statistical Tests", "Methods", 3);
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
    s.addNotes(notes.P3);
  }

  // ===========================================================================
  // P4 · Model Progression (Fig03)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Model Progression Across Both Datasets", "Models", 4);
    card(s, 0.45, 1.04, 12.43, 5.22);
    s.addImage(fitImage("Fig03_mainline_configurations.png", 0.65, 1.22, 12.03, 4.86));
    addBottomBar(s, "Freezing pretrained ResNet-50 and ViT-B/16 controls capacity and avoids overfitting on ~1,000-case cohorts.");
    s.addNotes(notes.P4);
  }

  // ===========================================================================
  // P5 · Track A: DDI Skin-Tone Sensitivity (Fig05 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "DDI Results — Fewer Missed Cancers, Limited Power", "Track A", 5);
    card(s, 0.45, 1.06, 8.20, 5.18);
    s.addImage(fitImage("Fig05_ddi_skin_sensitivity.png", 0.65, 1.32, 7.80, 4.46));
    s.addText("95% stratified image-level bootstrap CIs · FST I–II (n = 45) vs. FST V–VI (n = 48 malignant)", {
      x: 0.65, y: 5.84, w: 7.80, h: 0.30,
      fontFace: "Arial", fontSize: 11.5, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    // Right KPI summary card (replaces Supp-B mini-chart)
    accentTopCard(s, 8.88, 1.06, 4.00, 5.18, C.NAVY);
    s.addText("Key Quantitative Evidence", {
      x: 9.10, y: 1.26, w: 3.56, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    addKpiRow(s, 9.08, 1.72, 3.60, "0.599 → 0.737", "AUC jump: M1 → M4a (ViT 0.708)", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 2.82, 3.60, "+49 Cancers", "M4a vs M1 (McNemar p = 8.4×10⁻⁹)", C.NAVY, null);
    addKpiRow(s, 9.08, 3.82, 3.60, "40/48 → 17/48", "FST V–VI misses (26 are MF)", C.NAVY, null);
    addKpiRow(s, 9.08, 4.92, 3.60, "28.6 pp MDE", "Gap needed for 80% power (pH = 1.0)", C.CRIMSON, C.CRIMSON_BG);

    addBottomBar(s, "pH = 1.000 reflects wide intervals on 45 vs. 48 cancers — not proof that zero skin-tone gap exists.", C.CRIMSON);
    s.addNotes(notes.P5);
  }

  // ===========================================================================
  // P6 · DDI Extension — Staged Review Tradeoffs (SINGLE main Fig06 + 3-step bar + 3-row table)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "DDI Extension — Staged Review Tradeoffs", "Extension", 6);
    // Protocol isolation strip
    s.addShape("roundRect", {
      x: 0.45, y: 0.98, w: 12.43, h: 0.36,
      rectRadius: 0.05,
      fill: { color: "E9ECEF" },
      line: { color: C.CHARCOAL, pt: 0.6 },
    });
    s.addText("Exploratory Extension · Single 5-fold F/C/D/E + FairCal (*Stages 2–3 tuned on pooled cross-fold data)", {
      x: 0.60, y: 0.98, w: 12.13, h: 0.36,
      fontFace: "Arial", fontSize: 12, bold: true, color: C.CHARCOAL,
      align: "center", valign: "middle", margin: 0, isTextBox: true,
    });

    // Clean horizontal 3-step pipeline strip (replaces tiny Fig04)
    const steps = [
      { label: "Stage 1 · VisFusion + FC", sub: "Strict 5-fold · no API · dual backbone", fc: C.NAVY_BG, ec: C.NAVY, tc: C.NAVY },
      { label: "Stage 2 · SkinGuard P0 + FC*", sub: "B+Q+V blend · 240 in gray zone [42.5, 57.5%]", fc: C.CRIMSON_BG, ec: C.CRIMSON, tc: C.CRIMSON },
      { label: "Stage 3 · SkinGuard P2 + FC*", sub: "2-round review · 633 auto-exit · 18 handoffs", fc: C.CRIMSON_BG, ec: C.CRIMSON, tc: C.CRIMSON },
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

    // Bottom-right clean 3-row English comparison table
    const th = { fill: { color: C.NAVY }, color: C.WHITE, bold: true, fontSize: 14, fontFace: "Arial", align: "center", valign: "middle" };
    const td = (txt, bg, color = C.INK, bold = false, align = "center") => ({
      text: txt,
      options: { fill: { color: bg }, color, bold, fontSize: 14, fontFace: "Arial", align, valign: "middle" },
    });
    s.addTable([
      [{ text: "Stage", options: { ...th, align: "left" } }, { text: "AUC", options: th }, { text: "Acc", options: th }, { text: "Se", options: th }, { text: "Range", options: th }],
      [td("VisFusion + FC", C.CARD, C.NAVY, true, "left"), td("0.740", C.CARD), td("77.6%", C.CARD), td("49.4%", C.CARD), td("9.0 pp", C.CARD, C.NAVY, true)],
      [td("P0 + FC*", C.BG, C.INK, true, "left"), td("0.765", C.BG, C.NAVY, true), td("76.5%", C.BG), td("51.8%", C.BG), td("14.2 pp", C.BG)],
      [td("P2 + FC*", C.CARD, C.CRIMSON, true, "left"), td("0.753", C.CARD, C.CRIMSON, true), td("80.3%", C.CARD, C.CRIMSON, true), td("57.2%", C.CARD, C.CRIMSON, true), td("10.1 pp", C.CARD)],
    ], {
      x: 6.88, y: 2.52, w: 6.00, h: 2.48,
      colW: [1.96, 0.98, 1.00, 0.98, 1.08],
      rowH: [0.56, 0.64, 0.64, 0.64],
      border: { type: "solid", pt: 0.75, color: C.BORDER },
      margin: [6, 8, 6, 8],
    });

    // Single concise note card below table
    accentTopCard(s, 6.88, 5.20, 6.00, 1.04, C.CRIMSON);
    s.addText([
      { text: "Strict gain: +20 cases vs. ResNet+FC (p = 0.014). ", options: { bold: true, color: C.NAVY } },
      { text: "P2 auto-exit accuracy is 510/633 (80.6%), yet mixed-stage scores drop AUC by 0.012 and raise ECE10 to 0.080.", options: { color: C.INK } },
    ], {
      x: 7.08, y: 5.36, w: 5.60, h: 0.76,
      fontFace: "Arial", fontSize: 13.5, valign: "middle", lineSpacingMultiple: 1.2, margin: 0, isTextBox: true,
    });

    addBottomBar(s, "*Stages 2–3 use cross-fold pooled weights and OOF gray-zone width; external validation is required.", C.CRIMSON);
    s.addNotes(notes.P6);
  }

  // ===========================================================================
  // P7 · Track B: PAD Age Specificity (Fig07 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "PAD Results — Older Adults Did Not Worsen", "Track B", 7);
    card(s, 0.45, 1.06, 8.20, 5.18);
    s.addImage(fitImage("Fig07_pad_age_specificity.png", 0.65, 1.24, 7.80, 4.54));
    s.addText("Patient-clustered 95% bootstrap CIs (50,000 draws) · Age <50 (n = 180) vs. ≥65 (n = 115 benign)", {
      x: 0.65, y: 5.84, w: 7.80, h: 0.30,
      fontFace: "Arial", fontSize: 11.5, color: C.CHARCOAL, align: "center", margin: 0, isTextBox: true,
    });

    accentTopCard(s, 8.88, 1.06, 4.00, 5.18, C.CRIMSON);
    s.addText("Paired McNemar Check", {
      x: 9.10, y: 1.26, w: 3.56, h: 0.34,
      fontFace: "Arial", fontSize: 15.5, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    addKpiRow(s, 9.08, 1.72, 3.60, "0.919 / 0.954", "AUC of M4a / M4b (M1: 0.860)", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 2.82, 3.60, "−15.0 / −13.4 pp", "≥65 vs <50 gap (pH = 0.014 / 0.047)", C.CRIMSON, null);
    addKpiRow(s, 9.08, 3.82, 3.60, "+16 / −16", "≥65 benign (n=115): p = 1.000 (32 FPs)", C.CRIMSON, C.CRIMSON_BG);
    addKpiRow(s, 9.08, 4.92, 3.60, "−8 FPs (<50)", "Young group improved (+20 / −12)", C.NAVY, null);

    addBottomBar(s, "The gap widened because younger patients gained faster — total older false positives stayed flat at 32.", C.NAVY);
    s.addNotes(notes.P7);
  }

  // ===========================================================================
  // P8 · Track B Mechanism: Spectrum & Age Shortcut (Fig08 + KPI card)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "PAD Mechanism — Disease Mix and Age Shortcuts", "Mechanism", 8);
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
    addKpiRow(s, 9.08, 1.72, 3.60, "90% vs. 95%", "<50 nevi vs ≥65 SEK (only 6 older nevi)", C.NAVY, C.NAVY_BG);
    addKpiRow(s, 9.08, 2.82, 3.60, "72.5% Flat", "≥65 SEK Sp across M1, M4a, M4b", C.NAVY, null);
    addKpiRow(s, 9.08, 3.82, 3.60, "AUC = 0.706", "Age-only D1 (78% older malignant)", C.CHARCOAL, null);
    addKpiRow(s, 9.08, 4.92, 3.60, "−25.2 pp Gap", "M4a + Age (+0.007 AUC, pH < 0.002)", C.CRIMSON, C.CRIMSON_BG);

    addBottomBar(s, "Explicitly adding age adds minimal ranking gain (+0.007 AUC) while pushing the gap past −25 pp.", C.CRIMSON);
    s.addNotes(notes.P8);
  }

  // ===========================================================================
  // P9 · Track B Interventions & 10-Split Stability (Fig09)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "PAD Mitigation — Stability Across 10 Splits", "Mitigation", 9);
    card(s, 0.45, 1.04, 12.43, 3.92);
    s.addImage(fitImage("Fig09_pad_10split_stability.png", 0.65, 1.18, 12.03, 3.64));

    // Bottom 2 clean side-by-side comparison cards
    accentTopCard(s, 0.45, 5.14, 6.08, 1.76, C.NAVY);
    s.addText("M2 + M4a Feature Fusion (vs. M4a)", {
      x: 0.68, y: 5.30, w: 5.62, h: 0.34,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.NAVY, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "AUC up in 10 / 10 splits (+0.0231 main)", options: { bullet: true, breakLine: true } },
      { text: "Range narrows in 9 / 10 (pH = 0.264)", options: { bullet: true, breakLine: true } },
      { text: "No age label required at inference", options: { bullet: true } },
    ], {
      x: 0.68, y: 5.70, w: 5.62, h: 1.08,
      fontFace: "Arial", fontSize: 15, color: C.INK, paraSpaceAfter: 4, margin: 0, isTextBox: true,
    });

    accentTopCard(s, 6.80, 5.14, 6.08, 1.76, C.CRIMSON);
    s.addText("M4b + Group DRO (vs. M4b)", {
      x: 7.03, y: 5.30, w: 5.62, h: 0.34,
      fontFace: "Arial", fontSize: 16, bold: true, color: C.CRIMSON, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Range cut 3.6–10.4 pp (10/10); −11 SEK FPs", options: { bullet: true, breakLine: true } },
      { text: "AUC drops in 10 / 10 (−0.0077; +5 <50 FPs)", options: { bullet: true, breakLine: true } },
      { text: "vs. fixed equal-weight (1/6): +4.0 pp (pH = 0.113)", options: { bullet: true } },
    ], {
      x: 7.03, y: 5.70, w: 5.62, h: 1.08,
      fontFace: "Arial", fontSize: 15, color: C.INK, paraSpaceAfter: 4, margin: 0, isTextBox: true,
    });
    s.addNotes(notes.P9);
  }

  // ===========================================================================
  // P10 · Cross-Study Synthesis (3 Clean Cards + explicit * note)
  // ===========================================================================
  {
    const s = pres.addSlide();
    addHeader(s, "Cross-Study Synthesis and Limitations", "Synthesis", 10);

    const cards = [
      {
        title: "DDI · Skin Tone",
        sub: "Image-level · Sensitivity",
        accent: C.NAVY,
        items: [
          ["Finding", "M4a catches +49 more cancers than M1 (p = 8.4×10⁻⁹)."],
          ["Why", "Shape and texture features cut dark-skin misses (40 → 17 / 48)."],
          ["Limit", "No patient IDs; 45 vs. 48 cancers limit power (<28.6 pp)."],
        ],
      },
      {
        title: "PAD-UFES-20 · Age",
        sub: "Patient-level · Specificity",
        accent: C.NAVY,
        items: [
          ["Finding", "Older adults trail by 13–15 pp, yet total FPs stayed at 32."],
          ["Why", "Benign types shift with age (nevi → keratoses); age input hurts."],
          ["Limit", "Only 6 older nevi; fewer older benign spots biopsied."],
        ],
      },
      {
        title: "SkinGuard Extension*",
        sub: "Single 5-fold · FairCal",
        accent: C.CRIMSON,
        items: [
          ["Finding", "VisFusion+FC lifts Se; P2* hits 80.3% Acc and 57.2% Se."],
          ["Why", "Mixed-stage probabilities drop pooled AUC by 0.012."],
          ["Limit", "Tuned on pooled cross-fold data*; needs external test."],
        ],
      },
    ];

    cards.forEach((cd, idx) => {
      const cx = 0.45 + idx * 4.22;
      accentTopCard(s, cx, 1.24, 3.99, 4.86, cd.accent);
      s.addText(cd.title, {
        x: cx + 0.24, y: 1.50, w: 3.51, h: 0.40,
        fontFace: "Arial", fontSize: 19, bold: true, color: cd.accent, margin: 0, isTextBox: true,
      });
      s.addText(cd.sub, {
        x: cx + 0.24, y: 1.90, w: 3.51, h: 0.30,
        fontFace: "Arial", fontSize: 13, color: C.CHARCOAL, margin: 0, isTextBox: true,
      });
      s.addShape("line", {
        x: cx + 0.24, y: 2.30, w: 3.51, h: 0,
        line: { color: C.BORDER, pt: 0.8 },
      });
      cd.items.forEach(([k, v], j) => {
        const iy = 2.52 + j * 1.12;
        s.addText(k.toUpperCase(), {
          x: cx + 0.24, y: iy, w: 3.51, h: 0.26,
          fontFace: "Arial", fontSize: 11.5, bold: true, color: j === 2 ? C.CRIMSON : cd.accent,
          charSpacing: 1, margin: 0, isTextBox: true,
        });
        s.addText(v, {
          x: cx + 0.24, y: iy + 0.27, w: 3.51, h: 0.72,
          fontFace: "Arial", fontSize: 15, color: C.INK, lineSpacingMultiple: 1.2,
          valign: "top", margin: 0, isTextBox: true,
        });
      });
    });

    addBottomBar(s, "*Stages 2–3 use cross-fold pooled weights and gray-zone width selected on 651 OOF records.", C.CRIMSON);
    s.addNotes(notes.P10);
  }

  // ===========================================================================
  // P11 · E1 qa-matrix 4-Row Closing Takeaways (Bottom: Q&A ONLY)
  // ===========================================================================
  {
    const s = pres.addSlide();
    s.background = { color: C.BG };
    s.addText("SUMMARY  ·  THANK YOU", {
      x: 0.60, y: 0.44, w: 12.13, h: 0.42,
      fontFace: "Arial", fontSize: 13.5, bold: true, charSpacing: 2, color: C.CRIMSON,
      margin: 0, isTextBox: true,
    });
    s.addText("Four conclusions for fair medical AI evaluation", {
      x: 0.60, y: 0.86, w: 12.13, h: 0.62,
      fontFace: "Arial", fontSize: 28, bold: true, color: C.INK,
      margin: 0, isTextBox: true,
    });

    const rows = [
      { idx: "01", label: "Problem", color: C.NAVY, text: "Higher overall AUC does not guarantee equal errors at a fixed clinical threshold." },
      { idx: "02", label: "Findings", color: C.NAVY, text: "DDI misses drop sharply yet lack power; PAD older false alarms stayed unchanged." },
      { idx: "03", label: "Mechanism", color: C.CRIMSON, text: "Diagnosis mix confounds age gaps, and adding age widens false alarms." },
      { idx: "04", label: "Next Step", color: C.NAVY, text: "Validate M2+M4a (PAD) and VisFusion+FC (DDI) on external multi-center data." },
    ];
    rows.forEach((r, i) => {
      const ry = 1.82 + i * 1.12;
      card(s, 0.60, ry, 12.13, 0.90, C.CARD, C.BORDER, 0.75);
      s.addShape("rect", {
        x: 0.60, y: ry, w: 0.92, h: 0.90,
        fill: { color: r.color },
        line: { color: r.color, pt: 0 },
      });
      s.addText(r.idx, {
        x: 0.60, y: ry, w: 0.92, h: 0.90,
        fontFace: "Arial", fontSize: 22, bold: true, color: C.WHITE,
        align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(r.label, {
        x: 1.76, y: ry, w: 2.35, h: 0.90,
        fontFace: "Arial", fontSize: 17, bold: true, color: r.color,
        valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(r.text, {
        x: 4.18, y: ry, w: 8.30, h: 0.90,
        fontFace: "Arial", fontSize: 16, color: C.INK,
        valign: "middle", margin: 0, isTextBox: true,
      });
    });

    s.addText("Questions & Discussion", {
      x: 0.60, y: 6.56, w: 12.13, h: 0.42,
      fontFace: "Arial", fontSize: 15, bold: true, color: C.NAVY,
      align: "center", margin: 0, isTextBox: true,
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
