// build_deck.js — generates moe_rnnoise_presentation.pptx (3-5 min talk).
// Numbers come from development/results (test_v4, test_learned, test_xsource*,
// classifier_compare); figures from deliverables/report/figures.
// Run: NODE_PATH=<dir with node_modules/pptxgenjs> node build_deck.js [applyThemeModule]
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "report", "figures");
const OUT = path.join(HERE, "moe_rnnoise_presentation.pptx");

const THEME = {
  name: "MoE RNNoise",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2328", lt1: "FFFFFF", dk2: "1B2A38", lt2: "EEF1F4",
    accent1: "F47230", accent2: "257DE0", accent3: "00B894", accent4: "8A939B",
    accent5: "6A4CE2", accent6: "F2A600", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
// hex copies for chart options (hex-only there)
const HX = { ink: "1F2328", muted: "59636E", grid: "E3E6EA", rn: "257DE0", moe: "F47230",
  learn: "00B894", learnD: "00806A", gate: "A3ABB3", v1: "8A939B", v2: "6A4CE2" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Can a Mixture of Experts Architecture Improve RNNoise Performance on Specific Audio Disruptions?";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ── layouts ────────────────────────────────────────────────────────────────
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 8.8, h: 1.9,
      fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.3, w: 8.8, h: 1.4,
      fontSize: 16, color: C.background2, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_TOP",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 8.8, h: 0.8,
      fontSize: 32, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.4, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.5, y: 0.22, w: 6, h: 0.3,
      fontSize: 11, bold: true, color: C.accent1, charSpacing: 1.5 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.48, w: 9, h: 0.62,
      fontSize: 28, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "CSS 486 · MoE routing for RNNoise", options: { x: 0.5, y: 5.27, w: 5, h: 0.25,
      fontSize: 9, color: C.accent4 } } },
  ],
  slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontSize: 9, color: C.accent4, align: "right" },
});

const chartBase = () => ({
  catAxisLabelColor: HX.ink, valAxisLabelColor: HX.muted, catAxisLabelFontSize: 12, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: HX.grid, size: 0.75 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: HX.ink,
  showTitle: true, titleFontSize: 13, titleColor: HX.ink,
  barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
  valAxisLineShow: false,
});

function content(kicker, title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}

function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: name });
}

// ── 1. title ───────────────────────────────────────────────────────────────
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
  s.addText("Can a Mixture of Experts Architecture Improve RNNoise Performance on Specific Audio Disruptions?",
    { placeholder: "title" });
  s.addText([
    { text: "Your Name", options: { bold: true, breakLine: true } },
    { text: "CSS 486 · Final project · December 2026" },
  ], { placeholder: "body" });
  s.addNotes("Title. One sentence: this project tests whether routing audio to noise-specific experts can beat the general-purpose RNNoise denoiser on specific noise types.");
}

// ── 2. goals, objectives, related work ─────────────────────────────────────
{
  const s = content("Goals and related work", "Goal, objectives and related work", "Introduction");
  card(s, 0.5, 1.3, 4.3, 3.75, "goal card");
  s.addText([
    { text: "Goal", options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } },
    { text: "Better noise reduction than RNNoise on specific noise types, with equal or better speech fidelity.",
      options: { fontSize: 14, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Objectives", options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } },
    { text: "Classify the noise type every 1 s (the manager)", options: { bullet: true, breakLine: true } },
    { text: "Route each chunk to a matched expert", options: { bullet: true, breakLine: true } },
    { text: "Compare with RNNoise on standard metrics", options: { bullet: true, breakLine: true } },
    { text: "Keep it real-time capable", options: { bullet: true } },
  ], { x: 0.75, y: 1.45, w: 3.85, h: 3.5, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 4,
    isTextBox: true, objectName: "goals text" });

  const rows = [
    ["RNNoise (Valin, 2018)", "DSP + small GRU; one generalist model for all noise; 48\u00A0kHz, real time. Our baseline."],
    ["Mixture of Experts (Jacobs 1991; Shazeer 2017)", "A gating network routes each input to a specialist."],
    ["Spectral subtraction / gating (Boll, 1979)", "Classical, non-neural; suited to stationary noise."],
    ["Demucs, DeepFilterNet", "Stronger neural enhancers, but much heavier."],
  ];
  let y = 1.3;
  rows.forEach(([h, d], i) => {
    s.addText([
      { text: h, options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
      { text: d, options: { fontSize: 13, color: C.text1 } },
    ], { x: 5.2, y, w: 4.3, h: 0.86, valign: "top", margin: 0, isTextBox: true, objectName: `related ${i + 1}` });
    y += 0.95;
  });
  s.addNotes("Goal: beat RNNoise on specific noise types without hurting speech. Objectives: a manager that recognises the noise type every second, matched experts, a quantitative comparison with RNNoise, and real-time operation. Related work: RNNoise is a single generalist network; Mixture of Experts routes inputs to specialists; classical spectral methods and heavier neural enhancers bracket the design space.");
}

// ── 3. method: pipeline + experts ──────────────────────────────────────────
pres.addSection({ title: "Method" });
{
  const s = content("Method", "Pipeline: a manager routes each second to an expert", "Method");
  const boxes = [
    ["Input", "48 kHz audio,\n10 ms frames"],
    ["Features", "1 s chunk →\n40 MFCCs"],
    ["Manager CNN", "5 classes,\n32k parameters"],
    ["Confidence check", "unsure → plain\nRNNoise"],
    ["Expert", "DSP pre-filter +\nshared RNNoise"],
  ];
  const bw = 1.62, gap = 0.235, by = 1.3, bh = 1.0;
  boxes.forEach(([t, d], i) => {
    const x = 0.5 + i * (bw + gap);
    const hl = i === 2 || i === 4;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: bh, rectRadius: 0.08,
      fill: { color: hl ? C.text2 : C.background2 }, line: { color: hl ? C.text2 : C.background2 }, objectName: `step ${i + 1}` });
    s.addText([
      { text: t, options: { bold: true, fontSize: 13, breakLine: true } },
      { text: d, options: { fontSize: 11 } },
    ], { x, y: by, w: bw, h: bh, align: "center", valign: "middle", color: hl ? C.background1 : C.text1,
      margin: 2, isTextBox: true, objectName: `step ${i + 1} text` });
    if (i < boxes.length - 1) {
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.03, y: by + bh / 2 - 0.09, w: gap - 0.06, h: 0.18,
        fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `arrow ${i + 1}` });
    }
  });

  const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 12 };
  const cell = (t, b) => ({ text: t, options: { fontSize: 12, color: C.text1, bold: !!b } });
  s.addTable([
    [{ text: "Noise class", options: hdr }, { text: "Expert", options: hdr }],
    [cell("Clean speech", 1), cell("Pass-through (no processing)")],
    [cell("EMF / power-supply buzz", 1), cell("Adaptive harmonic notch comb (finds the buzz frequency) + RNNoise")],
    [cell("Plane cabin", 1), cell("45 Hz high-pass + RNNoise")],
    [cell("Keyboard clicks", 1), cell("50 Hz high-pass + RNNoise")],
    [cell("Fan hum", 1), cell("RNNoise")],
  ], { x: 0.5, y: 2.6, w: 5.9, colW: [1.95, 3.95], rowH: 0.36, border: { type: "solid", pt: 0.5, color: "D5DAE0" },
    fill: { color: "FFFFFF" }, valign: "middle", margin: [0, 0.06, 0, 0.06], objectName: "expert table" });

  s.addText([
    { text: "Zero-phase filters: no phase distortion of speech", options: { bullet: true, breakLine: true } },
    { text: "One shared RNNoise, delay-compensated", options: { bullet: true, breakLine: true } },
    { text: "Small SNR-based dry mix undoes over-suppression", options: { bullet: true, breakLine: true } },
    { text: "Streaming version: causal, ~41\u00A0ms latency", options: { bullet: true } },
  ], { x: 6.65, y: 2.6, w: 2.85, h: 2.2, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 6,
    isTextBox: true, objectName: "design notes" });
  s.addNotes("Every 10 ms frame belongs to a 1-second chunk. The manager, a small CNN on MFCC features, picks one of five classes. If it is not confident, the chunk goes to plain RNNoise. Otherwise the matching expert runs: a zero-phase DSP filter in front of one shared RNNoise. The key expert is EMF: it estimates the buzz fundamental and notches each harmonic. Clean speech is passed through untouched. A causal streaming version runs live at about 41 ms latency.");
}

// ── 4. method: data + evaluation ───────────────────────────────────────────
{
  const s = content("Method", "Data and evaluation", "Method");
  s.addText([
    { text: "Data", options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } },
    { text: "Speech: 5 h public-domain audiobook (one narrator)", options: { bullet: true, breakLine: true } },
    { text: "Noise: plane cabin (online), EMF buzz, keyboard, fan (self-recorded), 5–7 min each", options: { bullet: true, breakLine: true } },
    { text: "Mixed at −5 to 15 dB SNR, generated from a seed", options: { bullet: true } },
  ], { x: 0.5, y: 1.3, w: 4.4, h: 1.95, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 4,
    isTextBox: true, objectName: "data text" });

  // split bar
  s.addText("Every recording split by time, never by random chunk", { x: 0.5, y: 3.35, w: 4.4, h: 0.3,
    fontSize: 12, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "split caption" });
  const segs = [["Train 70 %", 0.7, C.text2, C.background1], ["Val", 0.1, C.accent4, C.background1],
    ["Test 20 %", 0.2, C.accent1, C.background1]];
  let sx = 0.5;
  segs.forEach(([t, f, fill, col], i) => {
    const w = 4.4 * f;
    s.addShape(pres.shapes.RECTANGLE, { x: sx, y: 3.72, w, h: 0.42, fill: { color: fill }, line: { color: "FFFFFF", width: 1.5 },
      objectName: `split ${i + 1}` });
    s.addText(t, { x: sx, y: 3.72, w, h: 0.42, fontSize: 11, bold: true, color: col, align: "center", valign: "middle",
      margin: 0, isTextBox: true, objectName: `split ${i + 1} label` });
    sx += w;
  });
  s.addText("Our midterm's 100 % manager accuracy came from a per-chunk split (train and test shared recordings). Corrected here.",
    { x: 0.5, y: 4.3, w: 4.4, h: 0.7, fontSize: 11, italic: true, color: C.accent4, margin: 0, valign: "top",
      isTextBox: true, objectName: "leak note" });

  card(s, 5.25, 1.3, 4.25, 3.75, "evaluation card");
  s.addText([
    { text: "Evaluation", options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } },
    { text: "Metrics: SI-SDR, PESQ (wideband), STOI", options: { bullet: true, breakLine: true } },
    { text: "Baseline: plain RNNoise", options: { bullet: true, breakLine: true } },
    { text: "Ablations: experts without routing; perfect (oracle) routing", options: { bullet: true, breakLine: true } },
    { text: "Other algorithms: 6 classifiers, spectral gating, learned neural experts", options: { bullet: true, breakLine: true } },
    { text: "Unseen-audio test: 6 new speakers (VCTK), new devices (ESC-50, DEMAND)", options: { bullet: true } },
  ], { x: 5.45, y: 1.45, w: 3.9, h: 3.5, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 6,
    isTextBox: true, objectName: "evaluation text" });
  s.addNotes("Speech is an audiobook; noise is four recordings, three of them recorded by me. Mixtures are generated on the fly at -5 to 15 dB. Each recording is split by time, so test audio is never seen in training; our midterm's 100 percent came from a leaky per-chunk split. We report SI-SDR, PESQ and STOI against plain RNNoise, with ablations, other algorithms, and a test on unseen speakers and devices.");
}

// ── 5. results vs RNNoise ──────────────────────────────────────────────────
pres.addSection({ title: "Results" });
{
  const s = content("Results", "MoE vs RNNoise on held-out audio", "Results");
  s.addChart(pres.charts.BAR, [
    { name: "RNNoise", labels: ["EMF buzz", "Plane", "Keyboard", "Fan", "Changing noise"], values: [9.11, 8.38, 9.18, 7.25, 9.86] },
    { name: "MoE (ours)", labels: ["EMF buzz", "Plane", "Keyboard", "Fan", "Changing noise"], values: [12.60, 9.08, 9.78, 7.53, 11.01] },
  ], { x: 0.4, y: 1.2, w: 6.0, h: 3.95, ...chartBase(), chartColors: [HX.rn, HX.moe],
    title: "SI-SDR (dB), mean over −5 to 15 dB SNR", valAxisMinVal: 0, valAxisMaxVal: 14, valAxisMajorUnit: 2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10, dataLabelColor: HX.ink,
    objectName: "results chart" });

  const stats = [
    ["+3.5 dB", "EMF buzz SI-SDR (+0.52 PESQ)"],
    ["4.64 vs 3.81", "clean-speech PESQ: left untouched"],
    ["≥ RNNoise", "in every noise class and SNR"],
    ["41 ms", "latency of the live version"],
  ];
  stats.forEach(([n, l], i) => {
    const y = 1.25 + i * 0.97;
    card(s, 6.65, y, 2.85, 0.85, `stat ${i + 1}`);
    s.addText([
      { text: n, options: { bold: true, fontSize: 22, color: C.accent1, breakLine: true } },
      { text: l, options: { fontSize: 12, color: C.text1 } },
    ], { x: 6.8, y, w: 2.6, h: 0.85, valign: "middle", margin: 0, isTextBox: true, objectName: `stat ${i + 1} text` });
  });
  s.addNotes("On held-out test audio the MoE is never worse than RNNoise. The largest gain is on power-supply buzz: plus 3.5 dB SI-SDR and half a PESQ point. Plane, keyboard and fan improve modestly. Clean speech passes through untouched, while RNNoise lowers its quality. On audio where the noise type keeps changing, routing still helps. The streaming version runs at about 41 milliseconds.");
}

// ── 6. EMF example ─────────────────────────────────────────────────────────
{
  const s = content("Results", "Where the gain comes from: power-supply buzz", "Results");
  s.addImage({ path: path.join(HERE, "emf_spectrogram_slide.png"), x: 1.0, y: 1.2, w: 8.0, h: 3.37,
    altText: "Spectrograms of a 0 dB EMF test clip: noisy input with horizontal buzz lines, RNNoise output with buzz lines remaining, MoE output with the lines removed",
    objectName: "spectrogram" });
  s.addText("RNNoise's wide frequency bands cannot isolate the narrow buzz harmonics, so the lines survive. The EMF expert notches each harmonic before RNNoise.",
    { x: 1.0, y: 4.62, w: 8.0, h: 0.55, fontSize: 14, color: C.text1, align: "left", valign: "top", margin: 0,
      isTextBox: true, objectName: "spectrogram caption" });
  s.addNotes("This is the same 0 dB test clip three times. The horizontal lines are the power-supply buzz and its harmonics. RNNoise works on about 22 wide bands, so it cannot remove a narrow tone without removing the speech in that band: the lines survive. The EMF expert finds the buzz frequency and notches each harmonic first.");
}

// ── 7. other algorithms ────────────────────────────────────────────────────
{
  const s = content("Results", "Comparison with other algorithms", "Results");
  const cats = ["EMF buzz", "Keyboard", "Plane", "Fan"];
  s.addChart(pres.charts.BAR, [
    { name: "Spectral gating (classical)", labels: cats, values: [5.57, 4.34, 5.12, 3.98] },
    { name: "RNNoise", labels: cats, values: [9.11, 9.18, 8.38, 7.25] },
    { name: "Learned GRU, 1 model (29k)", labels: cats, values: [10.12, 10.13, 9.06, 8.96] },
    { name: "Learned GRU experts (4 × 29k)", labels: cats, values: [10.26, 10.34, 9.28, 9.03] },
    { name: "DSP MoE (ours)", labels: cats, values: [12.60, 9.78, 9.08, 7.53] },
  ], { x: 0.4, y: 1.2, w: 6.1, h: 3.95, ...chartBase(), chartColors: [HX.gate, HX.rn, HX.learn, HX.learnD, HX.moe],
    title: "SI-SDR (dB), held-out test", valAxisMinVal: 0, valAxisMaxVal: 14, valAxisMajorUnit: 2, barGapWidthPct: 50,
    legendFontSize: 10, objectName: "algorithms chart" });

  card(s, 6.75, 1.25, 2.75, 1.95, "classifier card");
  s.addText([
    { text: "Manager: 6 classifiers", options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
    { text: "CNN, logistic regression, SVM, random forest, gradient boosting, MLP: all ≥\u00A098.7\u00A0% accurate. CNN kept: it flags unseen noise best (39\u00A0% vs 4–16\u00A0%).",
      options: { fontSize: 12, color: C.text1 } },
  ], { x: 6.9, y: 1.32, w: 2.5, h: 1.82, valign: "top", margin: 0, isTextBox: true, objectName: "classifier text" });
  card(s, 6.75, 3.35, 2.75, 1.8, "takeaway card");
  s.addText([
    { text: "Takeaway", options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
    { text: "The dedicated EMF filter wins clearly. Learned experts lead slightly on keyboard and fan. Classical gating trails RNNoise.",
      options: { fontSize: 12, color: C.text1 } },
  ], { x: 6.9, y: 3.42, w: 2.5, h: 1.66, valign: "top", margin: 0, isTextBox: true, objectName: "takeaway text" });
  s.addNotes("As second algorithms we compared denoisers and classifiers on the same test set. Classical spectral gating is 3 to 5 dB behind RNNoise. We also trained our own small GRU denoiser, once as one general model and once as four noise-specific experts: the experts beat the single model by only 0.1 to 0.2 dB, and both beat RNNoise on average. The DSP expert stays clearly best on EMF buzz. For the manager, six classifiers are all near-perfect; we keep the CNN because it best recognises noise it has never seen.");
}

// ── 8. generalization ──────────────────────────────────────────────────────
{
  const s = content("Results", "Generalization to unseen speakers and devices", "Results");
  s.addText("Trained on one recording per noise type, the manager fell to 71 % on new audio. Retrained with varied public and synthetic data: 91 %, and the MoE beats RNNoise in every class.",
    { x: 0.5, y: 1.15, w: 9.0, h: 0.55, fontSize: 14, color: C.text1, margin: 0, valign: "top",
      isTextBox: true, objectName: "generalization summary" });
  const c1 = ["Clean", "Plane", "EMF*", "Keyboard", "Fan*"];
  s.addChart(pres.charts.BAR, [
    { name: "Trained on our recordings", labels: c1, values: [25, 65, 59, 83, 86] },
    { name: "Trained on varied data", labels: c1, values: [92, 86, 100, 76, 100] },
  ], { x: 0.4, y: 1.8, w: 4.55, h: 3.35, ...chartBase(), chartColors: [HX.v1, HX.v2],
    title: "Manager accuracy on unseen audio (%)", valAxisMinVal: 0, valAxisMaxVal: 110, valAxisMajorUnit: 25,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 10, dataLabelColor: HX.ink,
    legendFontSize: 10, objectName: "manager accuracy chart" });
  const c2 = ["EMF*", "Keyboard", "Cabin", "Fan*"];
  s.addChart(pres.charts.BAR, [
    { name: "RNNoise", labels: c2, values: [7.97, 11.74, 11.42, 9.08] },
    { name: "MoE (varied-data manager)", labels: c2, values: [11.24, 12.50, 13.12, 9.41] },
  ], { x: 5.05, y: 1.8, w: 4.55, h: 3.35, ...chartBase(), chartColors: [HX.rn, HX.moe],
    title: "SI-SDR on unseen audio (dB)", valAxisMinVal: 0, valAxisMaxVal: 14, valAxisMajorUnit: 2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10, dataLabelColor: HX.ink,
    legendFontSize: 10, objectName: "unseen sisdr chart" });
  s.addText("* synthetic test noise. Unseen audio: 6 VCTK speakers, ESC-50 keyboards; Cabin = DEMAND car interior (plane expert).",
    { x: 3.2, y: 5.27, w: 5.7, h: 0.25, fontSize: 8, color: C.accent4, margin: 0, align: "right",
      isTextBox: true, objectName: "generalization footnote" });
  s.addNotes("We then tested on speakers and devices never used in training. The original manager, trained on one recording per noise type, dropped to 71 percent and recognised new speakers' clean speech only a quarter of the time. Retraining on varied data, public datasets plus synthetic buzz and fan noise with reverb and EQ augmentation, raised it to 91 percent, and the full MoE then beats RNNoise in every class. A scaling test showed that variety, not volume, drove the gain. EMF and fan test noise here is synthetic.");
}

// ── 9. demo placeholder ────────────────────────────────────────────────────
pres.addSection({ title: "Demo and conclusion" });
{
  const s = content("Demo", "Demo", "Demo and conclusion");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.4, y: 1.25, w: 7.2, h: 3.85, rectRadius: 0.1,
    fill: { color: C.background2 }, line: { color: C.accent4, width: 1.25, dashType: "dash" }, objectName: "demo video placeholder" });
  s.addText([
    { text: "Screen recording goes here", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: "Insert ▸ Video ▸ Video from file, then resize to this frame", options: { fontSize: 13, color: C.accent4 } },
  ], { x: 1.4, y: 1.25, w: 7.2, h: 3.85, align: "center", valign: "middle", isTextBox: true, objectName: "demo placeholder text" });
  s.addNotes("Demo (about 30-45 s). Suggested: the A/B player on the 0 dB EMF clip: noisy, then RNNoise, then MoE; point out the buzz that RNNoise leaves. Optionally the CLI printing the route for each second, or the live mode.");
}

// ── 10. conclusion ─────────────────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "DARK_TOP", sectionTitle: "Demo and conclusion" });
  s.addText("Conclusion", { placeholder: "title" });
  const pts = [
    ["Yes, for structured interference.", "EMF buzz: +3.5 dB SI-SDR, +0.52 PESQ. Smaller gains on plane, keyboard and fan."],
    ["Routing's value is restraint.", "Clean speech stays untouched; unsure chunks fall back to RNNoise."],
    ["Generalization needs varied data.", "Manager 71 % → 91 % on unseen audio; variety mattered more than volume."],
  ];
  pts.forEach(([h, d], i) => {
    const y = 1.35 + i * 1.0;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.06, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 },
      objectName: `point ${i + 1} badge` });
    s.addText(String(i + 1), { x: 0.6, y: y + 0.06, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1,
      align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `point ${i + 1} number` });
    s.addText([
      { text: h, options: { bold: true, fontSize: 17, color: C.background1, breakLine: true } },
      { text: d, options: { fontSize: 14, color: C.background2 } },
    ], { x: 1.35, y, w: 8.1, h: 0.85, valign: "top", margin: 0, isTextBox: true, objectName: `point ${i + 1} text` });
  });
  s.addText("Limitations: one recording session per noise type; synthetic EMF and fan noise in the unseen test; live mode not field-tested. AI-tool use is disclosed in the report.",
    { x: 0.6, y: 4.5, w: 8.8, h: 0.7, fontSize: 12, color: "C9D1D9", valign: "top", margin: 0,
      isTextBox: true, objectName: "limitations" });
  s.addNotes("To answer the question: yes, a Mixture of Experts clearly improves on RNNoise for structured, narrowband interference like power-supply buzz, and modestly elsewhere. Much of routing's value is knowing when not to process. And a fair test on new speakers and devices showed that training data variety matters more than model choice. Thank you, happy to take questions.");
}

// ── backup slides ──────────────────────────────────────────────────────────
pres.addSection({ title: "Backup" });
{
  const s = content("Backup", "Routing or filtering? (ablation)", "Backup");
  s.addImage({ path: path.join(FIG, "fig_ablation.png"), x: 1.2, y: 1.25, w: 7.6, h: 3.85, sizing: { type: "contain", w: 7.6, h: 3.85 },
    altText: "Ablation: RNNoise, RNNoise with dry mix, EMF expert applied to all audio, and the full MoE", objectName: "ablation figure" });
  s.addNotes("Q: Is it the routing or just the extra DSP? Applying the adaptive EMF filter to all audio gets most of the noisy-audio gain, because it only notches tones it finds. Routing adds value where the right action is not to process: clean speech PESQ 4.64 vs 4.17, keyboard, and changing noise (11.01 vs 10.81 dB).");
}
{
  const s = content("Backup", "Would more data help?", "Backup");
  s.addImage({ path: path.join(FIG, "fig_data_scaling.png"), x: 0.9, y: 1.25, w: 8.2, h: 3.85, sizing: { type: "contain", w: 8.2, h: 3.85 },
    altText: "Learned generalist SI-SDR versus share of external training sources: a jump from 0 to 10 percent, then nearly flat", objectName: "scaling figure" });
  s.addNotes("Q: Would more data help? Retraining with 10, 25, 50 and 100 percent of the external sources at a fixed data volume: 10 percent already gives +3.2 dB on unseen audio, the rest adds only +0.3 dB. Only keyboard, with real varied recordings, keeps improving. Q: Why was 100 percent accuracy invalid? Chunks of the same recording were in both train and test; with a time-region split and a new-device test it is 71 percent before and 91 percent after retraining.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  const themeMod = process.argv[2];
  if (themeMod) {
    const { applyTheme } = require(themeMod);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
