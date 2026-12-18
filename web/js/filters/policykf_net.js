/**
 * PolicyKF neural network forward pass and binary weight loader (Float64; mirrors
 * python/policykf/core/net.py and c/src/policykf_net.c).
 *
 * Architecture: L-layer GRU (with inter-layer pre-LN residuals and pre-head LN when L >= 2),
 * 4 control heads (lam, alpha, db, s), and a 2-layer SiLU calibration head (cal -> log_gamma).
 */

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function shiftedUnit(a, c) {
  if (a < -30.0) a = -30.0;
  else if (a > 30.0) a = 30.0;
  return -Math.expm1(-a) * sigmoid(a - c);
}

/** y[m] = W[m × n] · x[n] + b[m] */
function linear(y, W, b, x, m, n) {
  for (let i = 0; i < m; i++) {
    let s = 0.0;
    const row = i * n;
    for (let k = 0; k < n; k++) s += W[row + k] * x[k];
    y[i] = s + b[i];
  }
}

/** LayerNorm (eps = 1e-5, biased variance) */
function layerNorm(y, x, g, b, H) {
  let sum = 0.0;
  for (let j = 0; j < H; j++) sum += x[j];
  const mean = sum / H;
  let vsum = 0.0;
  for (let j = 0; j < H; j++) {
    const d = x[j] - mean;
    vsum += d * d;
  }
  const rstd = 1.0 / Math.sqrt(vsum / H + 1e-5);
  for (let j = 0; j < H; j++) {
    y[j] = (x[j] - mean) * rstd * g[j] + b[j];
  }
}

/** Single-layer GRUCell (matches torch.nn.GRUCell and policykf_net.c gate order exactly) */
function gruCell(g, dIn, H, x, hOld, hOldOff, hNew, gi, gh) {
  const H3 = 3 * H;
  linear(gi, g.w_ih, g.b_ih, x, H3, dIn);
  // gh = W_hh · h_old + b_hh
  for (let i = 0; i < H3; i++) {
    let s = 0.0;
    const row = i * H;
    for (let k = 0; k < H; k++) s += g.w_hh[row + k] * hOld[hOldOff + k];
    gh[i] = s + g.b_hh[i];
  }
  for (let j = 0; j < H; j++) {
    const r = sigmoid(gh[j] + gi[j]);
    const z = sigmoid(gh[H + j] + gi[H + j]);
    const n = Math.tanh(gi[2 * H + j] + gh[2 * H + j] * r);
    hNew[j] = (hOld[hOldOff + j] - n) * z + n;
  }
}

/**
 * Parse a manifest entry and binary weight buffer into a network object for policykfNetForward
 * (weights are losslessly promoted to Float64Array).
 */
export function loadPolicyKFNet(meta, arrayBuffer) {
  const cfg = meta.config;
  const H = cfg.hidden;
  const L = cfg.gru_layers ?? 1;
  const D = cfg.d_feat;
  const C = cfg.cal_hidden;
  const resln = !!cfg.gru_residual_ln;
  const nParams = meta.n_params;

  const dv = new DataView(arrayBuffer);
  const wbuf = new Float64Array(nParams);
  if (meta.dtype === 'float32') {
    if (arrayBuffer.byteLength !== nParams * 4) {
      throw new Error(`${meta.id} weight byte length mismatch: ${arrayBuffer.byteLength} !== ${nParams * 4}`);
    }
    for (let i = 0; i < nParams; i++) wbuf[i] = dv.getFloat32(i * 4, true);
  } else if (meta.dtype === 'float64') {
    if (arrayBuffer.byteLength !== nParams * 8) {
      throw new Error(`${meta.id} weight byte length mismatch: ${arrayBuffer.byteLength} !== ${nParams * 8}`);
    }
    for (let i = 0; i < nParams; i++) wbuf[i] = dv.getFloat64(i * 8, true);
  } else {
    throw new Error(`Unsupported weight dtype: ${meta.dtype}`);
  }

  let off = 0;
  const take = (n) => {
    const v = wbuf.subarray(off, off + n);
    off += n;
    return v;
  };

  const gru = [];
  for (let l = 0; l < L; l++) {
    const dIn = l === 0 ? D : H;
    gru.push({
      w_ih: take(3 * H * dIn),
      w_hh: take(3 * H * H),
      b_ih: take(3 * H),
      b_hh: take(3 * H),
    });
  }

  const lnG = new Array(L).fill(null);
  const lnB = new Array(L).fill(null);
  let outG = null, outB = null;
  if (resln) {
    for (let l = 1; l < L; l++) {
      lnG[l] = take(H);
      lnB[l] = take(H);
    }
    outG = take(H);
    outB = take(H);
  }

  const headW = [];
  const headB = [];
  for (let k = 0; k < 4; k++) {
    headW.push(take(2 * H));
    headB.push(take(2));
  }

  const calW1 = take(C * (H + D));
  const calB1 = take(C);
  const calW2 = take(2 * C);
  const calB2 = take(2);

  if (off !== nParams) {
    throw new Error(`${meta.id} weight slice length mismatch: ${off} !== ${nParams}`);
  }

  return {
    id: meta.id,
    label: meta.label,
    hidden: H,
    layers: L,
    dFeat: D,
    calHidden: C,
    resln,
    alphaFloorOne: !!cfg.alpha_floor_one,
    dzCompensated: cfg.dz_mode === 'compensated',
    lamMin: cfg.lam_min,
    alphaMax: cfg.alpha_max,
    shiftC: cfg.shift_c,
    logLamMin: Math.log(cfg.lam_min),
    logAlphaMax: Math.log(cfg.alpha_max),
    biasClip: cfg.bias_clip ?? 0.0,
    pRef: Float64Array.from(cfg.feature_p_ref_diag),
    rTrain: meta.r_train,
    evThreshold: meta.ev_threshold,
    evLog1pTref: Math.log1p(400.0),
    gru, lnG, lnB, outG, outB, headW, headB, calW1, calB1, calW2, calB2,
  };
}

/** Allocate a reusable forward-pass workspace for a single filter run. */
export function createNetWork(net) {
  const H = net.hidden, L = net.layers, D = net.dFeat, C = net.calHidden;
  return {
    hn: Array.from({ length: L }, () => new Float64Array(H)),
    o: new Float64Array(H),
    xin: new Float64Array(H),
    r: new Float64Array(H),
    gi: new Float64Array(3 * H),
    gh: new Float64Array(3 * H),
    a: [
      new Float64Array(2),
      new Float64Array(2),
      new Float64Array(2),
      new Float64Array(2),
      new Float64Array(2),
    ],
    calIn: new Float64Array(H + D),
    calH: new Float64Array(C),
    out: {
      logLam: new Float64Array(2),
      logAlpha: new Float64Array(2),
      dbUnit: new Float64Array(2),
      logS: new Float64Array(2),
      logGamma: new Float64Array(2),
    },
  };
}

/** Run one network forward step, updating hidden state h[L*H] in-place and writing outputs to work.out. */
export function policykfNetForward(net, feat, h, w) {
  const H = net.hidden, L = net.layers, D = net.dFeat, C = net.calHidden;

  // Layer 1 GRU
  gruCell(net.gru[0], D, H, feat, h, 0, w.hn[0], w.gi, w.gh);

  let top;
  if (L === 1) {
    top = w.hn[0];
  } else if (net.resln) {
    w.o.set(w.hn[0]);
    for (let l = 1; l < L; l++) {
      layerNorm(w.xin, w.o, net.lnG[l], net.lnB[l], H);
      gruCell(net.gru[l], H, H, w.xin, h, l * H, w.hn[l], w.gi, w.gh);
      for (let j = 0; j < H; j++) w.o[j] += w.hn[l][j];
    }
    layerNorm(w.r, w.o, net.outG, net.outB, H);
    top = w.r;
  } else {
    for (let l = 1; l < L; l++) {
      gruCell(net.gru[l], H, H, w.hn[l - 1], h, l * H, w.hn[l], w.gi, w.gh);
    }
    top = w.hn[L - 1];
  }

  // 4 control-head pre-activations
  for (let i = 0; i < 4; i++) {
    linear(w.a[i], net.headW[i], net.headB[i], top, 2, H);
  }

  // Calibration head: W2 * SiLU(W1 [top, feat] + b1) + b2
  w.calIn.set(top, 0);
  w.calIn.set(feat, H);
  linear(w.calH, net.calW1, net.calB1, w.calIn, C, H + D);
  for (let j = 0; j < C; j++) {
    const v = w.calH[j];
    w.calH[j] = v / (1.0 + Math.exp(-v));
  }
  linear(w.a[4], net.calW2, net.calB2, w.calH, 2, C);

  // Write back hidden state
  for (let l = 0; l < L; l++) h.set(w.hn[l], l * H);

  // Bounded output transforms
  const c = net.shiftC;
  const out = w.out;
  for (let i = 0; i < 2; i++) {
    out.logLam[i] = net.logLamMin * shiftedUnit(w.a[0][i], c);
    out.logAlpha[i] = net.logAlphaMax * shiftedUnit(w.a[1][i], c);
    out.dbUnit[i] = Math.tanh(w.a[2][i]);
    out.logS[i] = 3.0 * Math.tanh(w.a[3][i]);
    out.logGamma[i] = 3.0 * Math.tanh(w.a[4][i]);
  }
  return out;
}
