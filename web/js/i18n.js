/**
 * Bilingual (English/Chinese) UI string dictionary for the PolicyKF web demo
 * (centralizes all interface labels, card descriptions, chart text, status messages, and export notes).
 *
 * Language priority: URL param ?lang=zh / ?lang=en > localStorage('policykf-web-lang') > default English ('en').
 * Compatible with browser main thread, Web Worker, and Node test environments.
 */

const LANG_KEY = 'policykf-web-lang';

function normalizeLang(v) {
  if (!v) return null;
  const s = String(v).trim().toLowerCase();
  if (s === 'zh' || s === 'zh-cn' || s === 'zh-hans' || s === 'cn') return 'zh';
  if (s === 'en' || s.startsWith('en-')) return 'en';
  return null;
}

function detectInitialLang() {
  if (typeof window !== 'undefined' && window.location) {
    try {
      const q = normalizeLang(new URLSearchParams(window.location.search).get('lang'));
      if (q) return q;
    } catch { /* ignore */ }
  }
  if (typeof localStorage !== 'undefined') {
    try {
      const saved = normalizeLang(localStorage.getItem(LANG_KEY));
      if (saved) return saved;
    } catch { /* ignore */ }
  }
  return 'en';
}

let currentLang = detectInitialLang();

export function getLang() {
  return currentLang;
}

export function setLang(lang) {
  const next = normalizeLang(lang) || 'en';
  currentLang = next;
  if (typeof localStorage !== 'undefined') {
    try { localStorage.setItem(LANG_KEY, next); } catch { /* ignore */ }
  }
  if (typeof document !== 'undefined') {
    document.documentElement.lang = next === 'zh' ? 'zh-CN' : 'en';
    document.title = STRINGS[next].pageTitle;
  }
  if (typeof window !== 'undefined' && window.history && window.location) {
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.has('lang')) {
        url.searchParams.set('lang', next);
        window.history.replaceState(null, '', url.toString());
      }
    } catch { /* ignore */ }
  }
  return next;
}

export const STRINGS = {
  en: {
    pageTitle: 'PolicyKF Interactive Demo',
    langSwitchAria: 'Switch interface language',
    brandTitle: 'PolicyKF Interactive Demo',
    brandSubtitle: 'Learning to Control a Kalman Filter · Client-side Float64',
    badgeLoading: 'Engine: loading weights…',
    badgeTitle: 'Click to view browser-side weights and SHA-256 verification',
    badgeReady: ({ n }) => `Weights ready (${n}/${n} SHA-256 ✓)`,
    badgeFailed: 'Engine load failed',
    badgeWorkerErr: 'Worker error',
    fatalBanner: ({ error }) =>
      `Failed to initialize weights or Web Worker: ${error}<br><span class="small" style="color:#7d1a1a">If opened via file://, serve locally instead: python -m http.server -d web</span>`,
    workerErrorBanner: ({ error }) => `Web Worker runtime error: ${error}`,

    // Toolbar
    tbTrack: 'Track',
    tbExample: 'Example Track',
    tbRandom: 'Random CV Track',
    tbClear: 'Clear',
    tbNoise: 'Noise',
    tbShortcutTitle: 'Preset shortcuts: select one to toggle the matching cards and parameters (freely editable afterwards)',
    tbShortcutPlaceholder: 'Preset shortcuts…',
    tbGen: 'Generate',
    tbRegen: 'Regenerate',
    tbRuns: 'Runs N',
    tbRun: 'Run',
    tbCancel: 'Cancel',
    tbResults: 'Results ↓',
    tbCompoPrefix: 'Active noise composition: ',
    compoPrefix: 'Composition: ',
    compoEmpty: '—',
    compoOrderTitle: 'Composition order:',

    // Section 1: Track
    secTrack: '① Track',
    modeDrawn: 'Hand-drawn',
    modeRandom: 'Random CV',
    speedLabel: 'Speed',
    btnUndo: 'Undo waypoint',
    procNominalLabel: 'Add nominal process noise q to truth (random walk off the drawn path)',
    drawnHint: 'Canvas: click to add waypoint, drag waypoint to move, right-click waypoint to delete; drag blank space to pan, scroll to zoom.',
    stepsLabel: 'Steps T',
    trajSeedLabel: 'Track seed',
    randomHint: '2D constant-velocity (CV) model: x₀=[0, 0, 10, 10], nominal process noise q=0.5.',
    oodWarn: 'Note: turns on a hand-drawn track are out-of-distribution maneuvers (training uses a q=0.5 constant-velocity model), so all filters exhibit turn lag.',

    // Section 2: Noise
    secNoise: '② Noise Composition',
    secNoiseSub: 'multi-select cards; click to toggle and edit parameters',
    rulesSummary: 'Composition rules (fixed order)',
    noiseSeedLabel: 'Noise seed',
    x0SeedLabel: 'Init seed',
    btnReseed: 'Reseed',

    // Filter faults
    secFault: 'Filter Faults',
    secFaultSub: 'perturb the filter only; truth and measurements are unchanged',
    faultHint: 'Applied immediately after the measurement update at step k: PolicyKF perturbs only the KF state x̂ and covariance P (GRU state, b, EMA, and feedback are untouched); GPB1 and R-prior apply the same offset and P scaling to every posterior component before moment merging; VB baselines modify the current mean and covariance (SWRKF also updates the latest window entry). When both cards are enabled, each applies at its own step (or sums offsets and multiplies P scales if at the same step), and recovery is measured from the earliest fault.',

    // Section 3: Manual injection
    secInject: '③ Manual Injection',
    secInjectSub: 'applied last',
    injNone: 'Off',
    injOutlier: 'Measurement outlier',
    injBias: 'Bias window',
    injShock: 'Process shock',
    injAmp: 'Amplitude',
    injDir: 'Angle',
    injRandomPlaceholder: 'random',
    injHint: 'Choose a mode: click on the track or timeline for outliers/shocks; drag on the timeline for a bias window.',
    injEmpty: '(no manual injections)',
    injDelTitle: 'Remove',
    injItemOutlier: ({ k, t, sigma, angle }) => `Measurement outlier @k=${k} (t=${t} s): ${sigma}σ_R, angle ${angle}°`,
    injItemBias: ({ k0, k1, bx, by }) => `Bias window k=${k0}–${k1}: (${bx}, ${by})σ_R`,
    injItemShock: ({ k, t, dv, angle }) => `Process shock @k=${k} (t=${t} s): Δv=${dv} m/s, rel. heading ${angle}°`,

    // Section 4: Methods
    secMethods: '④ Methods',
    guardTitle: 'Per-channel standardized residual cap c=100; overrides the policy λ floor (1e-3) under extreme outliers to protect the KF update',
    guardLabel: 'Enable PolicyKF inference guardrail (c = 100)',
    rpriorNoteHtml: '<b>R-prior</b>: single run (N=1) only, slower (maintains 676 prior labels × 256 branches; excluded from Monte Carlo N&gt;1).',
    rpriorDisabledHint: 'Single run (N=1) only; switch Runs N to 1 to enable R-prior',
    btnRunAll: 'Run',
    btnAll: 'Select All',
    btnOurs: 'PolicyKF Only',
    methodMetaF64: 'Float64',
    methodMetaSlow: 'N=1 · slow',
    methodTooltipImpl: 'Implementation',

    // Section 5: Export/Import
    secIO: '⑤ Scenario & Export',
    btnExportJson: 'Export Scenario JSON',
    btnImportJson: 'Import Scenario JSON',
    btnExportPng: 'Export Results PNG',

    // Canvas card
    canvasTitle: 'Trajectory Canvas',
    canvasSub: 'units in m (east x, north y), adaptive grid',
    btnFit: 'Fit View',
    chkBase: 'Drawn path',
    chkTruth: 'Truth',
    chkZ: 'Measurements',
    chkEll: '95% covariance ellipse',
    canvasOrigin: 'Origin',
    canvasStart: 'Start',
    canvasFaultTag: 'Fault',
    canvasEmptyDrawn: 'Click to add waypoints (at least 2), drag to adjust, right-click to delete; or click "Random CV Track".',
    canvasScenErr: ({ err }) => `Scenario error: ${err}`,
    legendTruth: 'Truth',
    legendBase: 'Drawn path (base)',
    legendZ: 'Measurements',
    legendOutlier: 'Outlier',
    legendGhost: 'Ghost offset',
    legendBias: 'Bias',
    legendFault: '◆ Fault step',

    // Timeline card
    timelineTitle: 'Timeline',
    tlMeas: 'Meas.',
    tlProc: 'Proc.',
    tlNoScen: 'No scenario',
    tlKeyOutlier: 'Measurement outlier',
    tlKeyGhost: 'Ghost offset',
    tlKeyBias: 'Bias',
    tlKeyShock: 'Process shock',
    tlKeyFault: 'Filter fault',
    tlKeyManual: 'Manual injection',
    stepLabel: ({ k, t }) => `Step k=${k} (t=${t} s)`,
    stepEvOutlier: 'measurement outlier',
    stepEvGhost: 'ghost offset',
    stepEvBias: 'bias',
    stepEvProc: 'process shock',
    stepEvFault: 'filter fault',

    // Results table
    resultsTitle: 'Results Table',
    resultsEmpty: 'No results yet. Click "Run" in the toolbar; all filters run locally on the exact same measurements.',
    colMethod: 'Method',
    colRmse: 'Pos. RMSE (m)',
    colP95: 'P95 (m)',
    colMax: 'Max Error (m)',
    colTail50: 'Last-50 RMSE (m)',
    colDiv: 'Diverged',
    colRecSingle: 'Recovery steps (single)',
    colMs: 'Time / step (ms)',
    colMcMed: ({ n }) => `Median RMSE [Q1–Q3] (N=${n})`,
    colMcDiv: ({ n }) => `Divergences (N=${n})`,
    yes: 'Yes',
    no: 'No',
    failPrefix: 'Failed: ',
    resultsNote: ({ digest, T, mcN }) =>
      `Scenario digest ${digest}; T=${T} steps; left columns show the single run (canvas track)`
      + (mcN ? `, right columns show N=${mcN} Monte Carlo runs` : '')
      + '; timing is browser Web Worker wall time / T',
    recHeader: ({ n, t, multi }) =>
      `Fault Recovery (N=${n}, fault step k=${t}${multi ? ' [earliest fault]' : ''}; paired excess error staying within 10% of peak for 3 consecutive steps)`,
    recColMethod: 'Method',
    recColUnrec: 'Unrecovered',
    recColMed: 'Median recovery steps',
    recColP95: 'P95 recovery steps',
    recColPeak: 'Median peak excess (m²)',
    recColW: 'Window W',

    // Stats card
    statsTitle: 'Statistics',
    statsLogY: 'Log Y-axis',
    statsNoteMc: ({ n, ns0, ns1, xs0, xs1 }) =>
      `N=${n} Monte Carlo runs (noise seeds ${ns0}–${ns1}, init seeds ${xs0}–${xs1})`,
    statsNoteSingle: 'N=1: single run',
    statsEmpty: 'Run filters to view statistics.',
    boxTitleDefault: 'RMSE Distribution',
    boxTitleMc: ({ n }) => `Per-Run Position RMSE Distribution (N=${n})<small>box = IQR, whiskers = P5–P95, top label = divergences</small>`,
    boxTitleSingle: 'Single Run: Per-Step Position Error Distribution (N=1)<small>box = IQR, whiskers = P5–P95</small>',
    boxCapped: ({ km }) => `▲ Values above ${km} km clamped at top`,
    boxYMc: 'Position RMSE (m)',
    boxYSingle: 'Per-step position error (m)',
    boxDiv: 'Div.',
    ecdfTitle: 'Per-Step Position Error ECDF',
    ecdfSub: 'P95 and P99 marked',
    ecdfY: 'Fraction',
    ecdfX: 'Per-step position error (m, log)',
    timeTitleDefault: 'Position Error Over Time',
    timeTitleMc: ({ n }) => `Position Error Over Time: Median & 25–75% Band (N=${n})`,
    timeTitleSingle: 'Position Error Over Time (Single Run)',
    timeY: 'Position error (m)',
    paretoTitle: 'Accuracy vs. Runtime (Pareto)',
    paretoHintDefault: 'Lower-left is more accurate & faster; drag to zoom, double-click to reset',
    paretoHintZoomed: 'Zoomed in: double-click inside plot to reset',
    paretoNote: 'Green dashed line shows the Pareto frontier (no other method is both faster and more accurate); vertical bars show the interquartile range over N runs. Horizontal axis is measured in this browser\'s Web Worker (native JS Float64, single-threaded B=1) and depends on device/engine; see the repository C/Python tables for paper benchmark timings.',
    paretoX: 'Time per step (ms/step, log; browser Float64, B=1)',
    paretoYMc: 'Median RMSE (m)',
    paretoYSingle: 'RMSE (m)',
    paretoShapesPrefix: 'Shapes: ',
    paretoShapeOurs: 'PolicyKF',
    paretoShapeBaseline: 'VB baseline',
    paretoShapeBayes: 'Bayesian ref.',
    paretoShapeKf: 'KF',
    paretoHollowNote: 'Hollow = clipped to plot boundary',
    paretoTipMs: ({ v }) => `Time/step ${v} ms (browser Float64, B=1)`,
    paretoTipRmseSingle: ({ v }) => `RMSE ${v} m (single run)`,
    paretoTipRmseMc: ({ v, n }) => `Median RMSE ${v} m (N=${n})`,
    paretoTipIqr: ({ lo, hi }) => `IQR [${lo}, ${hi}] m`,
    paretoTipOut: 'Outside current axes; drawn on boundary',

    // Action charts card
    actionsTitle: 'What PolicyKF Is Doing',
    actionsSub: 'Per-step bounded actions output by the policy network (single run)',
    actionModelLabel: 'Model',
    actionsExplainHtml:
      '<p><b>λ (measurement trust)</b>: per measurement channel, R_eff = s_R·R₀/λ; λ=1 is nominal trust, λ→0.001 nearly rejects the measurement (drops on measurement outliers; can go below 0.001 when the guardrail triggers on extreme outliers). '
      + '<b>α (prior covariance inflation)</b>: position &amp; velocity blocks, P⁻ ← α^½P⁻α^½; α&gt;1 signals prediction mismatch (rises on process shocks and maneuvers). '
      + '<b>b</b>: estimated measurement bias (m), applied as z−b. <b>s</b>: slow Q/R scale (τ=20-step EMA). '
      + '<b>γ</b>: calibrates reported covariance P_rep=Γ^½P⁺Γ^½ only, outside the filter recursion.</p>',
    actionsEmpty: 'Run at least one PolicyKF model to inspect its action trajectories.',
    actLamTitle: 'λ (measurement trust; 1 = nominal, lower = down-weight)',
    actAlphaTitle: 'α (prior covariance inflation; >1 = inflate prediction)',
    actAlphaPos: 'α_pos',
    actAlphaVel: 'α_vel',
    actBTitle: 'b (estimated measurement bias)',
    actSTitle: 's (slow Q / R scale, τ=20 EMA)',
    actGammaTitle: 'γ (reported covariance calibration, outside recursion)',
    actGammaPos: 'γ_pos',
    actGammaVel: 'γ_vel',
    actTimeAxis: 'Time t (s)',

    // Weight verification card
    checkTitle: 'Weight Verification & Engine',
    checkLoading: 'Loading & verifying SHA-256…',
    checkLoadingBody: 'Loading PolicyKF W16/W32/W64 binary weights in Web Worker and verifying SHA-256…',
    checkFailed: 'Load failed',
    checkPassed: ({ n, kb }) => `All ${n} model weights passed SHA-256 verification (${kb} KB total, lossless conversion to Float64)`,
    checkColModel: 'Model',
    checkColParams: 'Parameters',
    checkColSize: 'File Size',
    checkColFormat: 'Storage Format',
    checkColBinSha: 'Binary SHA-256',
    checkColCkptSha: 'Source Checkpoint SHA-256',
    checkColStatus: 'Status',
    checkStatusPass: 'PASS',

    // Notes card
    notesTitle: 'Scales & Conventions',
    notesItems: [
      'All computation runs locally in your browser via a Web Worker using native IEEE-754 Float64 JavaScript—no server required and no data leaves your device.',
      'Nominal 2D constant-velocity model: sampling period T_s = 1 s, q = 0.5, r = 100 (σ_R = 10 m), P₀ = diag(1e4, 1e4, 100, 100); initial estimate x̂₀ = x₀ + chol(P₀)ε drawn from the init seed. Every filter receives only nominal Q₀, R₀, P₀, x̂₀, and measurements z—never the ground truth.',
      'Monte Carlo N: same track and noise settings, with run i using noise seed + i and init seed + i (run 0 is the canvas scenario). Uses a deterministic seeded PRNG (xoshiro128** + SplitMix64 substreams) for bitwise browser reproducibility with the same distribution as the Python generator.',
      'PolicyKF weights are exported directly from the public FP32 checkpoints, verified by SHA-256 on load, and promoted losslessly to Float64. Offline Node v24 verification against the Python reference confirms ≤ 1e-9 relative error across all 10 filters (including R-prior).',
      'R-prior is available in single run (N=1) only and is slower (~7–10 s for ~500 steps) because it evaluates 676 prior labels × 256 GPB branches per step; it is excluded from Monte Carlo (N>1).',
      'Divergence: non-finite estimate, or last-50-step position RMSE > 100 m. Fault recovery steps: paired excess squared error (with vs. without fault) staying within 10% of its post-fault peak for 3 consecutive steps within window W ≤ 100.',
    ],

    // Scenario chip / info / status
    scenBusy: 'Scenario: generating…',
    scenInsufficient: 'Scenario: need at least 2 waypoints',
    scenNone: 'Scenario: —',
    scenOk: ({ T, out, proc, faults }) =>
      `Scenario: ready (T=${T}, outliers ${out}, shocks ${proc}${faults ? `, faults ${faults}` : ''})`,
    scenErrChip: ({ err }) => `Scenario: error (${err})`,
    scenClearedMsg: 'Scenario changed: previous results cleared, click Run to recompute.',
    scenInfoHtml: ({ T, sec, lenKm, out, ghost, bias, proc, faults, digest, warnHtml }) =>
      `T = ${T} steps (${sec} s)` + (lenKm !== null ? `, path length ${lenKm} km` : '')
      + `<br>Outliers ${out}, ghost ${ghost}, bias ${bias}, process shocks ${proc}, faults ${faults}`
      + `<br>Scenario digest ${digest}${warnHtml}`,

    // Run progress / status / toasts
    toastWeightsLoading: 'Weights are still loading, please wait.',
    toastAlreadyRunning: 'A run is already in progress (click Cancel first).',
    toastInvalidScen: 'Invalid scenario; cannot run.',
    toastNoMethods: 'Please select at least one method.',
    toastRpriorMcSkipped: 'R-prior is single-run (N=1) only and was excluded from this Monte Carlo run.',
    toastRpriorTooLong: ({ T, max }) => `R-prior is limited to ${max} steps (current T=${T}); shorten the track or uncheck R-prior.`,
    toastShortcutApplied: ({ label }) => `Applied preset: ${label} (cards and parameters remain editable)`,
    toastClickNearTrack: 'Click within 25 px of the ground-truth trajectory.',
    toastDragBiasTimeline: 'Drag along the timeline below to select a bias window.',
    toastMcUpdated: 'Statistics updated: click "Results ↓" in the toolbar.',
    toastRunFailed: ({ err }) => `Run failed: ${err}`,
    toastNoExportScen: 'No scenario to export.',
    toastNoExportRes: 'No results to export.',
    toastImportFailed: ({ err }) => `Import failed: ${err}`,
    statusStarting: 'Starting…',
    statusRunningN: ({ n }) => `Running (N=${n})…`,
    statusCanceling: 'Canceling…',
    statusCanceledShort: 'Canceled',
    statusCanceledLong: 'Canceled (any completed single-run results are kept; Monte Carlo discarded).',
    statusFailedShort: 'Failed',
    statusFailedLong: ({ err }) => `Run failed: ${err}`,
    statusDoneShort: ({ sec }) => `Done ${sec} s`,
    statusDoneLong: ({ count, n, sec, digest }) =>
      `Done: ${count} methods, N=${n}, ${sec} s; shared measurements (digest ${digest})`,
    statusProgress: ({ phase, done, total, sec, eta }) =>
      `${phase} ${done}/${total} · ${sec} s${eta ? `, ~${eta} s left` : ''}`,
    statusProgressSide: ({ phase, done, total }) => `Running: ${phase} ${done}/${total}`,
    phaseSingle: 'Single run (B=1)',
    phaseSingleThenMc: 'Single run (B=1), then Monte Carlo',
    phaseRprior: 'R-prior (single run)',
    phaseRpriorBase: 'R-prior (no-fault ref.)',
    phaseMc: ({ i, n }) => `Monte Carlo ${i}/${n}`,
    phaseSummary: 'Summarizing',

    // Card UI
    cardReset: 'Reset',
    cardOffTitle: 'Disable card',
    cardSourcePrefix: 'Reference: ',
    cardSourceTipPrefix: 'Reference: ',
    paramRange: ({ min, max, unit, dflt }) => `Range ${min}–${max}${unit ? ' ' + unit : ''}, default ${dflt}`,

    // Export / Import
    exportJsonNote: 'Exported from PolicyKF static web demo; re-importing rebuilds the scenario deterministically from seeds using the same JS generator (digest is the first 16 hex chars of SHA-256).',
    exportDone: ({ name }) => `Exported: ${name}`,
    importWrongFormat: 'Not a PolicyKF demo scenario file',
    importCleared: 'Scenario imported',
    importDigestMatch: ({ digest }) => `<span class="pass">Reproducibility check passed</span>: digest ${digest}`,
    importDigestDiff: ({ fileDigest, curDigest }) =>
      `<span class="fail">Digest mismatch</span>: file ${fileDigest}, rebuilt ${curDigest} (expected if exported from the Python demo because PRNG streams differ, though distributions match)`,
    exportPngTitle: ({ time }) => `PolicyKF Interactive Demo Results (Browser Float64)  ${time}`,
    exportPngTrackDrawn: ({ nWp, speed }) => `Hand-drawn (${nWp} waypoints, speed ${speed} m/s)`,
    exportPngTrackRandom: 'Random CV (2D constant-velocity)',
    exportPngMeta: ({ track, T, Ts, nSeed, x0Seed, digest }) =>
      `Track: ${track}; T=${T} steps (T_s=${Ts} s); noise seed ${nSeed}; init seed ${x0Seed}; digest ${digest}`,
    exportPngCompo: ({ text }) => `Noise composition: ${text}`,
    exportPngStats: ({ n }) => (n ? `Statistics: N=${n}` : 'Statistics: not run'),
    exportPngCapWorld: 'Trajectory canvas (black: truth; dots: measurements, red = outlier; colored: estimates; ellipse: 95% covariance; ◆: fault)',
    exportPngCapTimeline: ({ k }) => `Timeline (current step k=${k})`,
    exportPngCapEcdf: 'Per-step position error ECDF (markers show P95 / P99)',
    exportPngCapPareto: 'Accuracy vs. runtime (Pareto; horizontal axis measured in browser Float64, B=1)',
    exportPngTableTitle: 'Results Table (shared measurements)',
    exportPngCols: ['Method', 'RMSE (m)', 'P95 (m)', 'Max (m)', 'Last-50 (m)', 'Div.', 'ms/step', 'Median RMSE [Q1–Q3]', 'Div. count', 'Recovery'],

    // Methods
    groupNames: {
      ours: 'PolicyKF (Ours)',
      classic: 'Classical & VB Baselines',
      slow: 'Bayesian Reference (Single Run)',
    },
    methods: {
      w16: { label: 'PolicyKF W16', impl: 'JS Float64 (Web Worker)', note: '2-layer residual LN-GRU (width 16) with inference guardrail' },
      w32: { label: 'PolicyKF W32', impl: 'JS Float64 (Web Worker)', note: '2-layer residual LN-GRU (width 32) with inference guardrail' },
      w64: { label: 'PolicyKF W64', impl: 'JS Float64 (Web Worker)', note: '2-layer residual LN-GRU (width 64) with inference guardrail' },
      kf: { label: 'KF', impl: 'JS Float64 (Web Worker)', note: 'Nominal Kalman filter with fixed Q₀ / R₀' },
      gpb1: { label: 'GPB1', impl: 'JS Float64 (Web Worker)', note: 'Deployable multi-model Bayesian filter (3×3 prior grid, order-1 GPB)' },
      aorkf: { label: 'AORKF', impl: 'JS Float64 (Web Worker)', note: 'Huang et al. adaptive outlier-robust KF (default parameters)' },
      ssmkf_s: { label: 'SSMKF-S', impl: 'JS Float64 (Web Worker)', note: 'Huang et al. separated-iteration SSM robust KF (default parameters)' },
      swrkf: { label: 'SWRKF', impl: 'JS Float64 (Web Worker)', note: 'Huang et al. sliding-window variational robust KF (default parameters)' },
      astf: { label: 'ASTF', impl: 'JS Float64 (Web Worker)', note: 'Huang et al. KL-adaptive Student-t filter (default parameters)' },
      rprior: { label: 'R-prior', impl: 'JS Float64 (Web Worker)', note: 'High-accuracy Bayesian reference under the training prior (single run only, slower)' },
    },

    // Cards & params
    choiceDir: { random: 'Random direction', fixed: 'Fixed direction' },
    choiceTvForm: { cos: 'Cosine modulation', range: 'Range-dependent' },
    nullMidpoint: 'Track midpoint',
    cards: {
      meas_outlier: {
        label: 'Measurement outliers',
        desc: 'With probability p, replace measurement noise variance by κ·R (replacement N(0, κR), not additive)',
        source: 'Benchmark B3 measurement side (heavy-tailed outlier mixture)',
        params: { p: 'Outlier prob. p', kappa: 'Variance scale κ' },
      },
      proc_shock: {
        label: 'Process shocks',
        desc: 'With probability p, replace process noise by an independent draw from N(0, κQ); alters ground truth',
        source: 'Benchmark B3 process side (impulsive process mixture)',
        params: { p: 'Shock prob. p', kappa: 'Variance scale κ' },
      },
      student_t: {
        label: 'Student-t noise',
        desc: 'Scale per-step variance by 1/λ with λ ~ Gamma(ν/2, 2/ν) (Student-t scale mixture); process ν=0 disables process side',
        source: 'Out-of-family heavy-tailed Student-t noise',
        params: { nu: 'Meas. dof ν', nu_proc: 'Proc. dof ν (0=off)' },
      },
      ghost: {
        label: 'Ghost offsets',
        desc: 'At each step, start a persistent k-step offset burst with probability p_start (fixed random direction per track)',
        source: 'Out-of-family persistent ghost offsets',
        params: { p_start: 'Burst prob.', k: 'Duration', amp: 'Amplitude' },
        units: { k: 'steps', amp: 'm' },
      },
      correlated: {
        label: 'Correlated noise',
        desc: 'Temporal AR(1): v_k = ρ_t·v_{k−1} + e_k (outliers acquire a correlated tail); cross-channel x/y correlation ρ_xy in R',
        source: 'Time-correlated AR(1) and cross-channel correlated noise',
        params: { rho_t: 'Temporal AR(1) ρ_t', rho_xy: 'Channel corr. ρ_xy' },
      },
      time_varying: {
        label: 'Time-varying noise',
        desc: 'Cosine: scale Q, R variances by c0 + c1·cos(π(k+1)/T); range-dependent: scale measurement noise by (1 + ‖p‖/d₀)',
        source: 'Cosine-modulated and range-dependent noise',
        params: {
          form: 'Form',
          cq0: 'Q mean c_q0',
          cq1: 'Q amp. c_q1',
          cr0: 'R mean c_r0',
          cr1: 'R amp. c_r1',
          d0: 'Range scale d₀',
        },
        units: { d0: 'm' },
      },
      bias_step: {
        label: 'Sensor bias step',
        desc: 'Add a constant measurement bias (magnitude m·σ_R) from step k_s until the end of the track',
        source: 'Single-step persistent sensor bias',
        params: { t_s: 'Start step k_s', mag: 'Magnitude m', dir: 'Direction', angle: 'Angle' },
        units: { t_s: 'step', mag: '×σ_R', angle: '°' },
      },
    },
    faults: {
      push_bias: {
        label: 'State offset fault',
        desc: 'After the measurement update at step k, push the filter position estimate by m·σ_R (truth and z unchanged)',
        source: 'Filter state-perturbation test (position offset)',
        params: { t: 'Step k', m: 'Magnitude m', dir: 'Direction', angle: 'Angle' },
        units: { t: 'step', m: '×σ_R', angle: '°' },
      },
      push_overconf: {
        label: 'Offset + overconfident P',
        desc: 'Push the position estimate by m·σ_R and multiply the filter covariance P by c (wrong and overconfident)',
        source: 'Filter state-perturbation test (offset + scaled P)',
        params: { t: 'Step k', m: 'Magnitude m', dir: 'Direction', angle: 'Angle', c: 'P scale c' },
        units: { t: 'step', m: '×σ_R', angle: '°' },
      },
    },
    shortcuts: {
      nominal: 'Nominal Gaussian (clean)',
      meas: 'Measurement outliers (B3 meas. side)',
      yh16: 'Measurement outliers + process shocks (B3)',
      c2a: 'Temporal AR(1) 0.5 + mild outliers',
      c2c: 'Temporal AR(1) 0.5 + heavy outliers',
      c3a: 'Cosine time-varying noise',
      o1a: 'Out-of-family: Student-t noise (ν=3)',
      o1b: 'Out-of-family: Student-t (meas ν=1.5, proc ν=3)',
      o2a: 'Out-of-family: channel corr. 0.7 + outliers',
      o4a: 'Out-of-family: range-dependent R (d₀=2000 m)',
      o5a: 'Out-of-family: ghost offsets',
      o5b: 'Out-of-family: strong ghost offsets',
      bias: 'Sensor bias step (3σ_R)',
      p2a: 'Filter fault: position offset 5σ_R',
      p2b: 'Filter fault: position offset 20σ_R',
      p3: 'Filter fault: offset 5σ_R & P×0.01',
      nofault: 'Clear filter faults',
    },
    compositionRules: [
      'Process noise: nominal N(0, Q₀) → cosine time-varying scale × process shock (replaced by κQ₀) × Student-t scale 1/λ → applied to truth (drawn mode keeps shock steps only by default).',
      'Measurement noise: nominal N(0, R) (including channel correlation ρ_xy) → cosine time-varying scale × outlier (variance replaced by κ×) × Student-t scale 1/λ.',
      '→ Temporal AR(1): v_k = ρ_t·v_{k−1} + e_k (applied to driving noise so outliers carry a correlated tail).',
      '→ Range-dependent scale × (1 + ‖p‖/d₀) → additive offsets: sensor bias step, ghost offsets → manual injections (applied last).',
      'Filter faults: modify filter state only after the measurement update at step k (ground truth and measurements are untouched).',
    ],
    compoFmt: {
      procNominal: 'nominal q',
      procDrawn: 'drawn (shocks only)',
      measNominal: 'nominal R',
      measCorr: ({ v }) => ` (channel corr. ρ_xy=${v})`,
      cosScale: ({ c0, c1 }) => `cosine × (${c0}+${c1}cos)`,
      shock: ({ p, k }) => `process shocks (p=${p}, κ=${k})`,
      outlier: ({ p, k }) => `measurement outliers (p=${p}, κ=${k})`,
      studentT: ({ nu }) => `Student-t (ν=${nu})`,
      ar1: ({ r }) => `AR(1) (ρ_t=${r})`,
      range: ({ d0 }) => `range × (1+‖p‖/${d0})`,
      mid: 'midpoint',
      biasStep: ({ ks, mag }) => `sensor bias step (k_s=${ks}, ${mag}σ_R)`,
      ghost: ({ p, k, amp }) => `ghost offsets (p=${p}, ${k} steps, ${amp} m)`,
      manual: ({ n }) => `${n} manual`,
      fault: ({ label, t, m, c }) => `${label} (k=${t}, ${m}σ_R${c !== null ? `, P×${c}` : ''})`,
      secMeas: 'Meas: ',
      secProc: 'Proc: ',
      secOff: 'Offsets: ',
      secFault: 'Faults: ',
      sep: '; ',
      listSep: ', ',
    },
    scenarioErrors: {
      speedPositive: 'Speed must be positive',
      minWaypoints: 'At least two distinct waypoints are required',
      trackTooShort: ({ L, step }) => `Track too short: length ${L} m is less than one step (${step} m)`,
      notNumber: ({ name, x }) => `${name} is not a finite number: ${x}`,
      outOfRange: ({ name, v, lo, hi }) => `${name}=${v} is out of range [${lo}, ${hi}]`,
      cardDict: ({ name }) => `Card "${name}" parameters must be an object`,
      invalidChoice: ({ card, param, v }) => `${card}.${param} value "${v}" is not an allowed option`,
      cosAmpGtMean: 'Time-varying noise: cosine amplitude c1 cannot exceed mean c0 (variance would become negative)',
      unknownMode: ({ mode }) => `Unknown track mode: ${mode}`,
      needTwoFiniteWp: 'Hand-drawn mode requires at least two finite waypoints',
      wpFormat: 'Waypoints must be [[x, y], ...]',
      wpBounds: 'Waypoint coordinates exceed ±1e6 m',
      unknownV1Preset: ({ p }) => `Unknown v1 noise preset: ${p}`,
      v1Warning: 'Legacy v1 scenario file: single preset converted to card composition; random stream differs from v1.',
      cardsDict: 'noise.cards must be an object',
      unknownCard: ({ k }) => `Unknown noise card: ${k}`,
      faultsDict: 'faults must be an object',
      unknownFault: ({ k }) => `Unknown filter fault: ${k}`,
      unknownManual: ({ kind }) => `Unknown manual injection type: ${kind}`,
      trackTooLong: ({ T, max }) => `Track has ${T} steps, exceeding limit ${max}; shorten the path or increase speed`,
      trackUnderMin: ({ T }) => `Track has only ${T} steps (minimum 10); draw a longer path or reduce speed`,
      warnShockOob: ({ k }) => `Manual shock at step ${k} exceeds track length; ignored`,
      warnBiasOob: ({ k }) => `Bias step start ${k} exceeds track length; ignored`,
      warnOutlierOob: ({ k }) => `Manual outlier at step ${k} exceeds track length; ignored`,
      warnManualBiasOob: ({ k }) => `Manual bias window start ${k} exceeds track length; ignored`,
      warnFaultOob: ({ label, t, maxT }) => `${label} at step ${t} is outside track (must be < ${maxT}); ignored`,
    },
  },

  zh: {
    pageTitle: 'PolicyKF 在线交互演示',
    langSwitchAria: '切换界面语言',
    brandTitle: 'PolicyKF 交互演示',
    brandSubtitle: '学习式噪声自适应卡尔曼滤波 · 浏览器端纯静态计算（Float64）',
    badgeLoading: '引擎：加载权重…',
    badgeTitle: '点击查看浏览器端权重与 SHA-256 校验详情',
    badgeReady: ({ n }) => `权重就绪（${n}/${n} SHA-256 ✓）`,
    badgeFailed: '引擎加载失败',
    badgeWorkerErr: 'Worker 异常',
    fatalBanner: ({ error }) =>
      `权重或 Web Worker 初始化失败：${error}<br><span class="small" style="color:#7d1a1a">若通过 file:// 打开，请改用本地静态服务器：python -m http.server -d web</span>`,
    workerErrorBanner: ({ error }) => `Web Worker 运行异常：${error}`,

    // Toolbar
    tbTrack: '轨迹',
    tbExample: '示例轨迹',
    tbRandom: '随机匀速轨迹',
    tbClear: '清空',
    tbNoise: '噪声',
    tbShortcutTitle: '组合快捷键：点一个就勾上对应卡片并填好参数（之后还能增删卡片、改参数）',
    tbShortcutPlaceholder: '组合快捷键…',
    tbGen: '生成场景',
    tbRegen: '重新生成',
    tbRuns: '统计次数 N',
    tbRun: '一键运行',
    tbCancel: '取消',
    tbResults: '查看结果 ↓',
    tbCompoPrefix: '当前噪声组合：',
    compoPrefix: '当前组合：',
    compoEmpty: '—',
    compoOrderTitle: '组合顺序：',

    // Section 1: Track
    secTrack: '① 轨迹',
    modeDrawn: '手绘',
    modeRandom: '随机匀速',
    speedLabel: '速度',
    btnUndo: '撤销上一个航点',
    procNominalLabel: '真值叠加名义过程噪声 q（会随机游走偏离画线）',
    drawnHint: '画布：单击加航点，拖动航点改位置，右键航点删除；拖空白处平移，滚轮缩放。',
    stepsLabel: '步数 T',
    trajSeedLabel: '轨迹种子',
    randomHint: '标准二维匀速（CV）模型：x₀=[0, 0, 10, 10]，名义过程噪声 q=0.5 随机游走。',
    oodWarn: '提示：手绘轨迹的转弯是训练分布外的机动（训练只见过 q=0.5 的匀速模型），所有方法在转弯处都会有滞后。',

    // Section 2: Noise
    secNoise: '② 噪声组合',
    secNoiseSub: '可多选，点卡片开关、展开改参数',
    rulesSummary: '组合规则（固定顺序）',
    noiseSeedLabel: '噪声种子',
    x0SeedLabel: '初值种子',
    btnReseed: '重抽',

    // Filter faults
    secFault: '滤波器故障',
    secFaultSub: '“推一下滤波器”，只改滤波器、不改真值和量测',
    faultHint: '在第 k 步量测更新之后施加：PolicyKF 只改 KF 的 x̂ 和 P（GRU 记忆、b、EMA、反馈不动）；GPB1 与 R-prior 对每个后验分量施加同样的偏移与缩放后再合并；VB 对照方法改当前时刻的均值与协方差，SWRKF 同步改窗口里当前时刻那一条。两张卡片同时选时各在自己的时刻施加（同一时刻则偏移相加、P 缩放相乘），恢复统计从最早的故障时刻算起。',

    // Section 3: Manual injection
    secInject: '③ 手动注入',
    secInjectSub: '最后一层叠加',
    injNone: '关闭',
    injOutlier: '量测野值',
    injBias: '时段偏置',
    injShock: '机动冲击',
    injAmp: '幅度',
    injDir: '方向',
    injRandomPlaceholder: '随机',
    injHint: '选类型后：野值/冲击在画布轨迹或时间轴上单击；偏置在时间轴上拖选时段。',
    injEmpty: '（暂无手动注入）',
    injDelTitle: '删除',
    injItemOutlier: ({ k, t, sigma, angle }) => `量测野值 @k=${k}（t=${t} s）：${sigma}σ_R，方向 ${angle}°`,
    injItemBias: ({ k0, k1, bx, by }) => `时段偏置 k=${k0}–${k1}：(${bx}, ${by})σ_R`,
    injItemShock: ({ k, t, dv, angle }) => `机动冲击 @k=${k}（t=${t} s）：Δv=${dv} m/s，相对航向 ${angle}°`,

    // Section 4: Methods
    secMethods: '④ 方法',
    guardTitle: '逐通道标准化残差上限 c=100，在极端野值下可突破网络 λ 下限 1e-3，保护 KF 更新',
    guardLabel: '启用 PolicyKF 推理期护栏（c = 100）',
    rpriorNoteHtml: '<b>R-prior</b>：仅单次运行（N=1），较慢（每步维护 676 个先验标签 × 256 分支），不参加蒙特卡洛统计（N&gt;1）。',
    rpriorDisabledHint: '仅单次运行（N=1）；请将统计次数 N 切为 1 后勾选 R-prior',
    btnRunAll: '一键运行',
    btnAll: '全选',
    btnOurs: '只选我们的',
    methodMetaF64: 'Float64',
    methodMetaSlow: '仅单次 · 较慢',
    methodTooltipImpl: '实现',

    // Section 5: Export/Import
    secIO: '⑤ 场景与导出',
    btnExportJson: '导出场景 JSON',
    btnImportJson: '导入场景 JSON',
    btnExportPng: '导出结果图 PNG',

    // Canvas card
    canvasTitle: '轨迹画布',
    canvasSub: '单位 m（东向 x、北向 y），网格自适应',
    btnFit: '适应视图',
    chkBase: '画线',
    chkTruth: '真值',
    chkZ: '观测',
    chkEll: '95% 协方差椭圆',
    canvasOrigin: '原点',
    canvasStart: '起点',
    canvasFaultTag: '故障',
    canvasEmptyDrawn: '单击添加航点（至少 2 个），拖动可调整，右键删除；也可以点「随机匀速轨迹」',
    canvasScenErr: ({ err }) => `场景出错：${err}`,
    legendTruth: '真值',
    legendBase: '画线（基准运动）',
    legendZ: '观测',
    legendOutlier: '野值',
    legendGhost: '鬼影',
    legendBias: '偏置',
    legendFault: '◆ 故障时刻',

    // Timeline card
    timelineTitle: '时间轴',
    tlMeas: '量测',
    tlProc: '过程',
    tlNoScen: '无场景',
    tlKeyOutlier: '量测野值',
    tlKeyGhost: '鬼影',
    tlKeyBias: '偏置',
    tlKeyShock: '过程冲击',
    tlKeyFault: '滤波器故障',
    tlKeyManual: '手动注入',
    stepLabel: ({ k, t }) => `当前 k=${k}（t=${t} s）`,
    stepEvOutlier: '量测野值',
    stepEvGhost: '鬼影',
    stepEvBias: '偏置',
    stepEvProc: '过程冲击',
    stepEvFault: '滤波器故障',

    // Results table
    resultsTitle: '结果表',
    resultsEmpty: '尚未运行。点工具条上的「一键运行」；所有方法在浏览器本地收到同一份观测。',
    colMethod: '方法',
    colRmse: '位置 RMSE (m)',
    colP95: 'P95 (m)',
    colMax: '最大误差 (m)',
    colTail50: '末50步 RMSE (m)',
    colDiv: '发散',
    colRecSingle: '恢复步数（本次）',
    colMs: '每步耗时 (ms)',
    colMcMed: ({ n }) => `RMSE 中位数 [Q1–Q3]（N=${n}）`,
    colMcDiv: ({ n }) => `发散次数（N=${n}）`,
    yes: '是',
    no: '否',
    failPrefix: '失败：',
    resultsNote: ({ digest, T, mcN }) =>
      `场景 digest ${digest}；T=${T} 步；前几列为单次运行（画布上的场景）`
      + (mcN ? `，右侧为 N=${mcN} 次蒙特卡洛` : '')
      + '；耗时为浏览器 Web Worker 实测墙钟 / T',
    recHeader: ({ n, t, multi }) =>
      `恢复情况（N=${n}，故障时刻 k=${t}${multi ? '（取最早的故障）' : ''}；逐轨迹配对超额误差在峰值之后连续 3 步回到 10% 峰值以内）`,
    recColMethod: '方法',
    recColUnrec: '未恢复比例',
    recColMed: '恢复步数中位数',
    recColP95: '恢复步数 P95',
    recColPeak: '峰值超额中位数 (m²)',
    recColW: '观察窗 W',

    // Stats card
    statsTitle: '统计图',
    statsLogY: '对数纵轴',
    statsNoteMc: ({ n, ns0, ns1, xs0, xs1 }) =>
      `N=${n} 次蒙特卡洛（噪声种子 ${ns0}–${ns1}，初值种子 ${xs0}–${xs1}）`,
    statsNoteSingle: 'N=1：单次运行',
    statsEmpty: '运行后显示。',
    boxTitleDefault: '各方法 RMSE 分布',
    boxTitleMc: ({ n }) => `各方法逐次位置 RMSE 分布（N=${n} 次）<small>箱=四分位，须=P5–P95，箱上数字=发散次数</small>`,
    boxTitleSingle: '单次运行：逐步位置误差分布（N=1）<small>箱=四分位，须=P5–P95</small>',
    boxCapped: ({ km }) => `▲ 超过 ${km} km 的值画在顶边`,
    boxYMc: '位置 RMSE (m)',
    boxYSingle: '逐步位置误差 (m)',
    boxDiv: '发散',
    ecdfTitle: '逐步位置误差累积分布（ECDF）',
    ecdfSub: '标出 P95、P99',
    ecdfY: '比例',
    ecdfX: '逐步位置误差 (m，对数)',
    timeTitleDefault: '位置误差随时间',
    timeTitleMc: ({ n }) => `位置误差随时间：中位数与 25–75% 分位带（N=${n}）`,
    timeTitleSingle: '位置误差随时间（单次运行）',
    timeY: '位置误差 (m)',
    paretoTitle: '精度与耗时（帕累托）',
    paretoHintDefault: '越靠左下越又准又快；拖选放大，双击复位',
    paretoHintZoomed: '已放大：双击图内复位',
    paretoNote: '绿色虚线为帕累托前沿（没有别的方法又更快又更准），竖线为 N 次 RMSE 的四分位范围。横轴为当前浏览器 Web Worker 实测（原生 JS Float64，单线程 B=1），与设备及浏览器引擎有关；论文正式计时见仓库 C/Python 基准表。',
    paretoX: '每步耗时 (ms/步，对数；浏览器端 Float64 实测，B=1)',
    paretoYMc: 'RMSE 中位数 (m)',
    paretoYSingle: 'RMSE (m)',
    paretoShapesPrefix: '形状：',
    paretoShapeOurs: '我们的',
    paretoShapeBaseline: '传统鲁棒',
    paretoShapeBayes: '贝叶斯参考',
    paretoShapeKf: '名义 KF',
    paretoHollowNote: '空心 = 超出坐标范围，画在边界上',
    paretoTipMs: ({ v }) => `每步耗时 ${v} ms（浏览器端实测，B=1）`,
    paretoTipRmseSingle: ({ v }) => `RMSE ${v} m（单次运行）`,
    paretoTipRmseMc: ({ v, n }) => `RMSE 中位数 ${v} m（N=${n}）`,
    paretoTipIqr: ({ lo, hi }) => `四分位范围 [${lo}, ${hi}] m`,
    paretoTipOut: '超出当前坐标范围，画在边界上',

    // Action charts card
    actionsTitle: '我们的方法在做什么',
    actionsSub: 'PolicyKF 网络每步输出的动作（模型实际输出，单次运行）',
    actionModelLabel: '模型',
    actionsExplainHtml:
      '<p><b>λ（信量测多少）</b>：每个量测通道一个，R_eff = s_R·R₀/λ；λ=1 按名义信任，λ→0.001 几乎不信这一步量测（量测野值处应下降；极端野值触发护栏时可低于 0.001）。'
      + '<b>α（放大预测协方差）</b>：位置块/速度块各一个，P⁻ ← α^½P⁻α^½；α&gt;1 表示「预测可能错了」（过程冲击、机动处应上升）。'
      + '<b>b</b>：估计的量测偏置（m），更新时用 z−b。<b>s</b>：Q、R 的慢变尺度（τ=20 步 EMA）。'
      + '<b>γ</b>：只标定上报协方差 P_rep=Γ^½P⁺Γ^½，不进入递推。</p>',
    actionsEmpty: '运行至少一个 PolicyKF 模型后显示其动作曲线。',
    actLamTitle: 'λ（信量测多少；1=名义，越小越不信）',
    actAlphaTitle: 'α（放大预测协方差；>1 表示预测可能错了）',
    actAlphaPos: 'α_位置',
    actAlphaVel: 'α_速度',
    actBTitle: 'b（量测偏置估计）',
    actSTitle: 's（Q、R 慢变尺度，τ=20 步 EMA）',
    actGammaTitle: 'γ（上报协方差标定，不进递推）',
    actGammaPos: 'γ_位置',
    actGammaVel: 'γ_速度',
    actTimeAxis: '时间 t (s)',

    // Weight verification card
    checkTitle: '权重校验与算法引擎',
    checkLoading: '加载与 SHA-256 校验中…',
    checkLoadingBody: '正在 Web Worker 中加载 PolicyKF W16/W32/W64 二进制权重并校验 SHA-256…',
    checkFailed: '加载失败',
    checkPassed: ({ n, kb }) => `全部 ${n} 个模型权重 SHA-256 校验通过（总计 ${kb} KB，加载后无损转 Float64）`,
    checkColModel: '模型',
    checkColParams: '参数量',
    checkColSize: '存储体积',
    checkColFormat: '存储格式',
    checkColBinSha: '二进制 SHA-256',
    checkColCkptSha: '源 checkpoint SHA-256',
    checkColStatus: '状态',
    checkStatusPass: '通过',

    // Notes card
    notesTitle: '尺度与约定',
    notesItems: [
      '全部计算在浏览器本地 Web Worker 中以原生 JavaScript（IEEE-754 Float64）完成，不上传数据、无需后端服务。',
      '标准二维匀速（CV）跟踪模型：采样间隔 T_s=1 s，q=0.5，r=100（σ_R=10 m），P₀=diag(1e4, 1e4, 100, 100)；初值 x̂₀=x₀+chol(P₀)ε（按初值种子抽取）。所有滤波器只拿到名义 Q₀/R₀、P₀、x̂₀ 与量测 z，不接触真值。',
      '统计次数 N：同一轨迹、同一噪声设置，第 i 次用噪声种子 + i、初值种子 + i（第 0 次即画布场景）。场景采用独立带种子 PRNG（xoshiro128** + SplitMix64 子流），同一种子在浏览器端逐位可复现；与 Python 生成器同分布。',
      'PolicyKF 权重直接导出自公开 FP32 checkpoint，浏览器加载时校验 SHA-256 并无损转为 Float64；离线数值核对（Node v24 对照 Python）确认全部 10 个方法（含 R-prior）估计相对误差均 ≤1e-9。',
      'R-prior 仅在单次运行（N=1）中提供，较慢（约 500 步需 7–10 s，每步维护 676 个先验标签 × 256 个 GPB 分支），不参加蒙特卡洛统计（N>1）。',
      '发散定义：非有限，或末 50 步位置 RMSE > 100 m。恢复步数定义：逐轨迹配对超额误差（有故障 vs 无故障）在峰值之后连续 3 步回到 10% 峰值以内；观察窗 W 取到轨迹末尾，最多 100 步。',
    ],

    // Scenario chip / info / status
    scenBusy: '场景：生成中…',
    scenInsufficient: '场景：航点不足（至少 2 个）',
    scenNone: '场景：—',
    scenOk: ({ T, out, proc, faults }) =>
      `场景：已生成（T=${T} 步，野值 ${out} 个，冲击 ${proc} 次${faults ? `，故障 ${faults} 次` : ''}）`,
    scenErrChip: ({ err }) => `场景：出错（${err}）`,
    scenClearedMsg: '场景已改变：旧结果已清空，请重新运行',
    scenInfoHtml: ({ T, sec, lenKm, out, ghost, bias, proc, faults, digest, warnHtml }) =>
      `T = ${T} 步（${sec} s）` + (lenKm !== null ? `，画线长 ${lenKm} km` : '')
      + `<br>量测野值 ${out} 步、鬼影 ${ghost} 步、偏置 ${bias} 步、过程冲击 ${proc} 步、故障 ${faults} 次`
      + `<br>场景 digest ${digest}${warnHtml}`,

    // Run progress / status / toasts
    toastWeightsLoading: '权重仍在加载，请稍候',
    toastAlreadyRunning: '上一次运行尚未结束（可先取消）',
    toastInvalidScen: '场景无效，无法运行',
    toastNoMethods: '请至少勾选一个方法',
    toastRpriorMcSkipped: 'R-prior 仅在单次运行（N=1）中提供，已从本次蒙特卡洛中排除',
    toastRpriorTooLong: ({ T, max }) => `R-prior 限 ${max} 步以内（当前 T=${T} 步），请缩短轨迹或取消勾选 R-prior`,
    toastShortcutApplied: ({ label }) => `已应用组合：${label}（之后还能增删卡片、改参数）`,
    toastClickNearTrack: '请点在真值轨迹附近（25 像素内）',
    toastDragBiasTimeline: '时段偏置请在下方时间轴上拖选',
    toastMcUpdated: '统计图已更新：点工具条上的「查看结果 ↓」',
    toastRunFailed: ({ err }) => `运行失败：${err}`,
    toastNoExportScen: '没有可导出的场景',
    toastNoExportRes: '没有可导出的结果',
    toastImportFailed: ({ err }) => `导入失败：${err}`,
    statusStarting: '启动计算…',
    statusRunningN: ({ n }) => `运行中（N=${n}）…`,
    statusCanceling: '取消中…',
    statusCanceledShort: '已取消',
    statusCanceledLong: '已取消（单次运行若已完成则保留，统计结果丢弃）',
    statusFailedShort: '失败',
    statusFailedLong: ({ err }) => `运行失败：${err}`,
    statusDoneShort: ({ sec }) => `完成 ${sec} s`,
    statusDoneLong: ({ count, n, sec, digest }) =>
      `完成：${count} 个方法、N=${n}，耗时 ${sec} s；同一份观测（digest ${digest}）`,
    statusProgress: ({ phase, done, total, sec, eta }) =>
      `${phase} ${done}/${total} · ${sec} s${eta ? `，约还需 ${eta} s` : ''}`,
    statusProgressSide: ({ phase, done, total }) => `运行中：${phase} ${done}/${total}`,
    phaseSingle: '单次运行（B=1）',
    phaseSingleThenMc: '单次运行（B=1），随后蒙特卡洛',
    phaseRprior: 'R-prior（单次）',
    phaseRpriorBase: 'R-prior（无故障对照）',
    phaseMc: ({ i, n }) => `蒙特卡洛 ${i}/${n}`,
    phaseSummary: '汇总统计',

    // Card UI
    cardReset: '恢复默认',
    cardOffTitle: '取消选中',
    cardSourcePrefix: '参考场景：',
    cardSourceTipPrefix: '参考场景：',
    paramRange: ({ min, max, unit, dflt }) => `范围 ${min}–${max}${unit ? ' ' + unit : ''}，默认 ${dflt}`,

    // Export / Import
    exportJsonNote: '纯静态浏览器端导出；导入后由同一 JS 生成器按种子重建，digest 用于复现校验（SHA-256 前 16 位）',
    exportDone: ({ name }) => `已导出：${name}`,
    importWrongFormat: '不是本演示导出的场景文件',
    importCleared: '已导入场景',
    importDigestMatch: ({ digest }) => `<span class="pass">复现校验一致</span>：digest ${digest}`,
    importDigestDiff: ({ fileDigest, curDigest }) =>
      `<span class="fail">digest 不同</span>：文件 ${fileDigest}，当前重建 ${curDigest}（若来自 Python 版导出，因 PRNG 独立实现，统计同分布但样本序列不同）`,
    exportPngTitle: ({ time }) => `PolicyKF 交互演示结果（浏览器端 Float64）  ${time}`,
    exportPngTrackDrawn: ({ nWp, speed }) => `手绘 ${nWp} 个航点，速度 ${speed} m/s`,
    exportPngTrackRandom: '随机匀速（标准二维 CV）',
    exportPngMeta: ({ track, T, Ts, nSeed, x0Seed, digest }) =>
      `轨迹：${track}；T=${T} 步（T_s=${Ts} s）；噪声种子 ${nSeed}；初值种子 ${x0Seed}；digest ${digest}`,
    exportPngCompo: ({ text }) => `当前噪声组合：${text}`,
    exportPngStats: ({ n }) => (n ? `统计：N=${n}` : '统计：未运行'),
    exportPngCapWorld: '轨迹画布（黑：真值；点：观测，红=野值；彩色：各方法估计；椭圆：当前时刻 95% 协方差；◆：故障时刻）',
    exportPngCapTimeline: ({ k }) => `时间轴（当前 k=${k}）`,
    exportPngCapEcdf: '逐步位置误差累积分布（ECDF，点为各方法 P95/P99）',
    exportPngCapPareto: '精度与耗时（帕累托；横轴为浏览器端 Float64 实测 B=1）',
    exportPngTableTitle: '结果表（同一份观测）',
    exportPngCols: ['方法', 'RMSE (m)', 'P95 (m)', '最大 (m)', '末50步 (m)', '发散', 'ms/步', 'RMSE 中位数 [Q1–Q3]', '发散次数', '恢复步数'],

    // Methods
    groupNames: {
      ours: '我们的（PolicyKF）',
      classic: '传统与对照方法',
      slow: '贝叶斯参考（仅单次）',
    },
    methods: {
      w16: { label: 'PolicyKF W16', impl: 'JS Float64（Web Worker）', note: '两层残差 LN-GRU（宽 16），含推理期护栏' },
      w32: { label: 'PolicyKF W32', impl: 'JS Float64（Web Worker）', note: '两层残差 LN-GRU（宽 32），含推理期护栏' },
      w64: { label: 'PolicyKF W64', impl: 'JS Float64（Web Worker）', note: '两层残差 LN-GRU（宽 64），含推理期护栏' },
      kf: { label: '名义 KF', impl: 'JS Float64（Web Worker）', note: '名义 Q₀/R₀ 的标准卡尔曼滤波器' },
      gpb1: { label: 'GPB1', impl: 'JS Float64（Web Worker）', note: '可部署多模型贝叶斯滤波（3×3 先验网格，1 阶 GPB）' },
      aorkf: { label: 'AORKF', impl: 'JS Float64（Web Worker）', note: 'Huang 等：自适应抗野值鲁棒 KF（作者默认参数）' },
      ssmkf_s: { label: 'SSMKF-S', impl: 'JS Float64（Web Worker）', note: 'Huang 等：SSM 分离迭代鲁棒 KF（作者默认参数）' },
      swrkf: { label: 'SWRKF', impl: 'JS Float64（Web Worker）', note: 'Huang 等：滑窗变分鲁棒 KF（作者默认参数）' },
      astf: { label: 'ASTF', impl: 'JS Float64（Web Worker）', note: 'Huang 等：KL 自适应 Student-t 滤波（作者默认参数）' },
      rprior: { label: 'R-prior', impl: 'JS Float64（Web Worker）', note: '训练先验内的高精度贝叶斯参考（仅单次运行，较慢）' },
    },

    // Cards & params
    choiceDir: { random: '随机方向', fixed: '指定方向' },
    choiceTvForm: { cos: '余弦调制', range: '随距离变化' },
    nullMidpoint: '轨迹中点',
    cards: {
      meas_outlier: {
        label: '量测野值',
        desc: '以概率 p 把该步量测噪声换成 κ 倍方差（替换为 N(0, κR)，不是叠加）',
        source: '基准场景 B3 量测侧（重尾野值混合）',
        params: { p: '野值概率 p', kappa: '倍数 κ' },
      },
      proc_shock: {
        label: '过程冲击',
        desc: '以概率 p 把该步过程噪声换成 κ 倍方差的独立抽样（替换）；真值随之改变',
        source: '基准场景 B3 过程侧（突发过程冲击混合）',
        params: { p: '冲击概率 p', kappa: '倍数 κ' },
      },
      student_t: {
        label: 'Student-t 噪声',
        desc: '每步方差乘 1/λ，λ~Gamma(ν/2, 2/ν)（Student-t 尺度混合）；过程 ν=0 表示过程侧不加',
        source: '族外重尾 Student-t 噪声',
        params: { nu: '量测 ν', nu_proc: '过程 ν（0=关）' },
      },
      ghost: {
        label: '鬼影偏移',
        desc: '每步以突发概率开始一段持续 k 步的固定偏移（方向每条轨迹随机一次），加在量测上',
        source: '族外持续鬼影偏移',
        params: { p_start: '突发概率', k: '持续步数', amp: '幅度' },
        units: { k: '步', amp: 'm' },
      },
      correlated: {
        label: '相关噪声',
        desc: '时间相关：驱动噪声经 AR(1) v_k=ρ_t·v_{k−1}+e_k（野值随之拖尾）；通道相关：R 的 x/y 相关系数 ρ_xy',
        source: '时间相关 AR(1) 与通道相关噪声',
        params: { rho_t: '时间 AR(1) ρ_t', rho_xy: '通道相关 ρ_xy' },
      },
      time_varying: {
        label: '时变噪声',
        desc: '余弦调制：Q、R 方差分别乘 c0+c1·cos(π(k+1)/T)；随距离：量测噪声乘 (1+‖p‖/d₀)',
        source: '余弦时变与随距离变化噪声',
        params: {
          form: '形式',
          cq0: 'Q 均值 c_q0',
          cq1: 'Q 幅度 c_q1',
          cr0: 'R 均值 c_r0',
          cr1: 'R 幅度 c_r1',
          d0: '距离尺度 d₀',
        },
        units: { d0: 'm' },
      },
      bias_step: {
        label: '传感器偏置阶跃',
        desc: '从时刻 k_s 起量测加上恒定偏置（幅度 m·σ_R），直到末尾',
        source: '单次阶跃传感器偏置',
        params: { t_s: '起始时刻 k_s', mag: '幅度 m', dir: '方向', angle: '方向角' },
        units: { t_s: '步', mag: '×σ_R', angle: '°' },
      },
    },
    faults: {
      push_bias: {
        label: '估计值推偏',
        desc: '第 k 步量测更新之后，把滤波器的位置估计推开 m·σ_R（真值与量测都不变）',
        source: '滤波器扰动测试（位置推偏）',
        params: { t: '时刻 k', m: '幅度 m', dir: '方向', angle: '方向角' },
        units: { t: '步', m: '×σ_R', angle: '°' },
      },
      push_overconf: {
        label: '推偏且过度自信',
        desc: '在推偏的基础上把滤波器的协方差 P 乘以 c（错了还很确定）',
        source: '滤波器扰动测试（推偏且协方差缩放）',
        params: { t: '时刻 k', m: '幅度 m', dir: '方向', angle: '方向角', c: 'P 缩放 c' },
        units: { t: '步', m: '×σ_R', angle: '°' },
      },
    },
    shortcuts: {
      nominal: '名义高斯（无野值）',
      meas: '量测野值（基准 B3 量测侧）',
      yh16: '量测野值 + 过程冲击（基准 B3）',
      c2a: '时间相关 AR(1) 0.5 + 轻度野值',
      c2c: '时间相关 AR(1) 0.5 + 强野值',
      c3a: '余弦时变噪声',
      o1a: '族外：Student-t 噪声（ν=3）',
      o1b: '族外：重尾 Student-t（量测 ν=1.5，过程 ν=3）',
      o2a: '族外：通道相关 0.7 + 野值',
      o4a: '族外：随距离增大 R（d₀=2000 m）',
      o5a: '族外：鬼影偏移',
      o5b: '族外：强鬼影偏移',
      bias: '传感器偏置阶跃（3σ_R）',
      p2a: '滤波器故障：推偏 5σ_R',
      p2b: '滤波器故障：推偏 20σ_R',
      p3: '滤波器故障：推偏 5σ_R 且 P×0.01',
      nofault: '清除滤波器故障',
    },
    compositionRules: [
      '过程噪声：名义 N(0, Q₀) → 余弦时变尺度 × 过程冲击（该步换成 κQ₀ 的独立抽样）× Student-t 尺度 1/λ → 作用在真值上（画线模式默认只保留冲击步）。',
      '量测噪声：名义 N(0, R)（R 含通道相关 ρ_xy）→ 余弦时变尺度 × 量测野值（该步方差改为 κ 倍，替换不叠加）× Student-t 尺度 1/λ。',
      '→ 时间相关 AR(1)：v_k = ρ_t·v_{k−1} + e_k（作用在驱动噪声上，野值随之拖尾）。',
      '→ 随距离尺度 × (1+‖p‖/d₀) → 加性偏移：传感器偏置阶跃、鬼影偏移 → 手动注入（最后一层）。',
      '滤波器故障：只改滤波器，在第 k 步量测更新之后施加（真值与量测均不变）。',
    ],
    compoFmt: {
      procNominal: '名义 q',
      procDrawn: '画线（只留冲击步）',
      measNominal: '名义 R',
      measCorr: ({ v }) => `（通道相关 ρ_xy=${v}）`,
      cosScale: ({ c0, c1 }) => `余弦×(${c0}+${c1}cos)`,
      shock: ({ p, k }) => `过程冲击(p=${p}, κ=${k})`,
      outlier: ({ p, k }) => `量测野值(p=${p}, κ=${k})`,
      studentT: ({ nu }) => `Student-t(ν=${nu})`,
      ar1: ({ r }) => `AR(1)(ρ_t=${r})`,
      range: ({ d0 }) => `距离×(1+‖p‖/${d0})`,
      mid: '中点',
      biasStep: ({ ks, mag }) => `传感器偏置阶跃(k_s=${ks}, ${mag}σ_R)`,
      ghost: ({ p, k, amp }) => `鬼影偏移(${p}, ${k} 步, ${amp} m)`,
      manual: ({ n }) => `手动 ${n} 项`,
      fault: ({ label, t, m, c }) => `${label}(k=${t}, ${m}σ_R${c !== null ? `, P×${c}` : ''})`,
      secMeas: '量测：',
      secProc: '过程：',
      secOff: '偏移：',
      secFault: '故障：',
      sep: '；',
      listSep: '，',
    },
    scenarioErrors: {
      speedPositive: '速度必须为正',
      minWaypoints: '至少需要两个不重合的航点',
      trackTooShort: ({ L, step }) => `轨迹太短：总长 ${L} m，不足一个采样步 ${step} m`,
      notNumber: ({ name, x }) => `${name} 不是数值: ${x}`,
      outOfRange: ({ name, v, lo, hi }) => `${name}=${v} 超出范围 [${lo}, ${hi}]`,
      cardDict: ({ name }) => `卡片 ${name} 的参数应为字典`,
      invalidChoice: ({ card, param, v }) => `${card}.${param} 取值 ${v} 不在可选项中`,
      cosAmpGtMean: '时变噪声：余弦幅度 c1 不能大于均值 c0（否则方差为负）',
      unknownMode: ({ mode }) => `未知轨迹模式 ${mode}`,
      needTwoFiniteWp: '手绘模式至少需要两个有限的航点',
      wpFormat: '航点格式应为 [[x, y], ...]',
      wpBounds: '航点坐标超出 ±1e6 m',
      unknownV1Preset: ({ p }) => `未知的 v1 噪声预设 ${p}`,
      v1Warning: 'v1 场景文件：单选预设已按卡片组合重建，随机流与 v1 不同',
      cardsDict: 'noise.cards 应为 {卡片名: 参数}',
      unknownCard: ({ k }) => `未知噪声卡片 ${k}`,
      faultsDict: 'faults 应为字典',
      unknownFault: ({ k }) => `未知滤波器故障 ${k}`,
      unknownManual: ({ kind }) => `未知手动注入类型 ${kind}`,
      trackTooLong: ({ T, max }) => `轨迹 ${T} 步超过上限 ${max}；请缩短轨迹或提高速度`,
      trackUnderMin: ({ T }) => `轨迹只有 ${T} 步，至少需要 10 步；请画长一些或降低速度`,
      warnShockOob: ({ k }) => `机动冲击步 ${k} 超出轨迹长度，已忽略`,
      warnBiasOob: ({ k }) => `偏置阶跃起点 ${k} 超出轨迹长度，已忽略`,
      warnOutlierOob: ({ k }) => `量测野值步 ${k} 超出轨迹长度，已忽略`,
      warnManualBiasOob: ({ k }) => `偏置时段起点 ${k} 超出轨迹长度，已忽略`,
      warnFaultOob: ({ label, t, maxT }) => `${label} 时刻 ${t} 不在轨迹内（须 < ${maxT}），已忽略`,
    },
  },
};

export function dict(lang = currentLang) {
  return STRINGS[lang] || STRINGS.en;
}

/** Look up a string by key; if the value is a function, evaluate it with params. */
export function t(key, params = null, lang = currentLang) {
  const d = dict(lang);
  const val = d[key] !== undefined ? d[key] : STRINGS.en[key];
  if (typeof val === 'function') return val(params || {});
  return val !== undefined ? val : key;
}

/** Get localized copy for a card (noise / fault). */
export function cardText(group, name, lang = currentLang) {
  const d = dict(lang);
  return (group === 'noise' ? d.cards : d.faults)[name];
}

/** Get localized copy for a method (label, impl, note). */
export function methodText(id, lang = currentLang) {
  const d = dict(lang);
  return d.methods[id] || { label: id, impl: '', note: '' };
}

/** Get the localized name for a shortcut preset. */
export function shortcutLabel(id, lang = currentLang) {
  const d = dict(lang);
  return d.shortcuts[id] || id;
}

/** Get the localized label for a card choice option. */
export function choiceLabel(paramKey, optionVal, lang = currentLang) {
  const d = dict(lang);
  if (paramKey === 'dir') return d.choiceDir[optionVal] || optionVal;
  if (paramKey === 'form') return d.choiceTvForm[optionVal] || optionVal;
  return optionVal;
}

/** Get the localized message for a scenario validation error / warning. */
export function scenarioMsg(key, params = null, lang = currentLang) {
  const d = dict(lang);
  const val = d.scenarioErrors[key] ?? STRINGS.en.scenarioErrors[key];
  if (typeof val === 'function') return val(params || {});
  return val || key;
}
