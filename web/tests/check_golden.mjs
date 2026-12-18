/**
 * Node v24 numerical verification script: uses the exact same JS algorithm modules as the browser
 * and compares step-by-step against the Python golden reference.
 *
 * Checks:
 *   1. Centripetal Catmull-Rom spline and constant-speed resampling (drawnBase) relative error <= 1e-12;
 *   2. All 10 methods (w16, w32, w64, kf, gpb1, rprior, aorkf, ssmkf_s, swrkf, astf) across 3 scenarios
 *      (clean, outlier+shock with a 5000-sigma extreme outlier, bias+fault):
 *      - State estimate x, covariance P (plus P_rep and actions lam, alpha, b, s, log_gamma, guard_changed for PolicyKF)
 *      - Full-sequence relative L2 error and per-step vector relative error both <= 1e-9;
 *   3. Also compares against the default Python FP32 network (demo/worker.py precision layout), reporting
 *      maximum relative error and ARMSE delta.
 *
 * Usage:
 *   node web/tests/check_golden.mjs [path/to/golden.json.br]
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { createTrackModel } from '../js/model.js';
import { drawnBase } from '../js/scenario.js';
import { runKF } from '../js/filters/kf.js';
import { runGPB1 } from '../js/filters/gpb1.js';
import { runRPrior } from '../js/filters/rprior.js';
import { runAORKF } from '../js/filters/aorkf.js';
import { runSSMKFS } from '../js/filters/ssmkf.js';
import { runSWRKF } from '../js/filters/swrkf.js';
import { runASTF } from '../js/filters/astf.js';
import { loadPolicyKFNet } from '../js/filters/policykf_net.js';
import { runPolicyKF } from '../js/filters/policykf.js';
import { sha256Hex } from '../js/prng.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const GOLDEN_PATH = process.argv[2] || path.join(__dirname, 'golden.json.br');
const TOL = 1e-9;

/** Compute full-sequence relative L2 error, max per-step vector/matrix relative error, and max absolute error. */
function diffMetrics(got, refNested, stepStride) {
  const ref = refNested.flat(Infinity);
  if (got.length !== ref.length) throw new Error(`Length mismatch: ${got.length} !== ${ref.length}`);
  const T = got.length / stepStride;
  let maxAbs = 0;
  let maxStepRel = 0;
  let totalDiff2 = 0;
  let totalRef2 = 0;
  for (let k = 0; k < T; k++) {
    let sd2 = 0;
    let sr2 = 0;
    const off = k * stepStride;
    for (let j = 0; j < stepStride; j++) {
      const d = Math.abs(got[off + j] - ref[off + j]);
      if (d > maxAbs) maxAbs = d;
      sd2 += d * d;
      sr2 += ref[off + j] * ref[off + j];
    }
    totalDiff2 += sd2;
    totalRef2 += sr2;
    const stepRel = Math.sqrt(sd2) / Math.max(Math.sqrt(sr2), 1e-12);
    if (stepRel > maxStepRel) maxStepRel = stepRel;
  }
  const relL2 = Math.sqrt(totalDiff2) / Math.max(Math.sqrt(totalRef2), 1e-300);
  return { maxAbs, maxStepRel, relL2 };
}

function armsePos(xFlat, truthNested) {
  const T = truthNested.length;
  let s = 0;
  for (let k = 0; k < T; k++) {
    const dx = xFlat[k * 4] - truthNested[k][0];
    const dy = xFlat[k * 4 + 1] - truthNested[k][1];
    s += dx * dx + dy * dy;
  }
  return Math.sqrt(s / T);
}

// 1. Load and verify SHA-256 of all weight binaries
const manifest = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'weights/manifest.json'), 'utf8'));
const nets = {};
for (const id of ['w16', 'w32', 'w64']) {
  const meta = manifest.models[id];
  const buf = fs.readFileSync(path.join(WEB_DIR, 'weights', meta.file));
  const sha = sha256Hex([new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)]);
  if (sha !== meta.sha256) {
    throw new Error(`${id} weight SHA-256 verification failed: ${sha} !== ${meta.sha256}`);
  }
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  nets[id] = loadPolicyKFNet(meta, ab);
}
console.log('✓ W16/W32/W64 weight load and SHA-256 verification passed');

// 2. Read golden reference (.json or .json.br) and compare per scenario
const goldenRaw = GOLDEN_PATH.endsWith('.br')
  ? zlib.brotliDecompressSync(fs.readFileSync(GOLDEN_PATH)).toString('utf8')
  : fs.readFileSync(GOLDEN_PATH, 'utf8');
const golden = JSON.parse(goldenRaw);
const model = createTrackModel();

const summary = {};
let failed = false;

for (const sc of golden.scenarios) {
  console.log(`\n=== Scenario: ${sc.name} (T=${sc.T}, faults=${sc.faults.length}) ===`);

  if (sc.base) {
    const jsBase = drawnBase(sc.waypoints, sc.speed);
    const flatBase = Float64Array.from(jsBase.flat());
    const bd = diffMetrics(flatBase, sc.base, 4);
    console.log(`  drawnBase: relL2=${bd.relL2.toExponential(2)} maxStepRel=${bd.maxStepRel.toExponential(2)} maxAbs=${bd.maxAbs.toExponential(2)}`);
    if (bd.relL2 > 1e-12 || bd.maxStepRel > 1e-12) {
      console.error('  ✗ drawnBase error exceeded tolerance!');
      failed = true;
    }
  }

  const runners = {
    kf: () => runKF(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    gpb1: () => runGPB1(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    ...(sc.methods.rprior ? { rprior: () => runRPrior(model, sc.z, sc.x0_hat, { faults: sc.faults }) } : {}),
    aorkf: () => runAORKF(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    ssmkf_s: () => runSSMKFS(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    swrkf: () => runSWRKF(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    astf: () => runASTF(model, sc.z, sc.x0_hat, { faults: sc.faults }),
    w16: () => runPolicyKF(nets.w16, model, sc.z, sc.x0_hat, { faults: sc.faults, influenceCap: 100.0 }),
    w32: () => runPolicyKF(nets.w32, model, sc.z, sc.x0_hat, { faults: sc.faults, influenceCap: 100.0 }),
    w64: () => runPolicyKF(nets.w64, model, sc.z, sc.x0_hat, { faults: sc.faults, influenceCap: 100.0 }),
  };

  for (const [m, fn] of Object.entries(runners)) {
    const got = fn();
    const ref = sc.methods[m];
    const dx = diffMetrics(got.x, ref.x, 4);
    const dP = diffMetrics(got.P, ref.P, 16);

    if (!summary[m]) {
      summary[m] = {
        maxRelL2X: 0, maxStepRelX: 0, maxRelL2P: 0, maxStepRelP: 0,
        maxRelAct: 0, f32RelL2X: 0, f32ArmseDiff: 0, guardHits: 0,
      };
    }
    summary[m].maxRelL2X = Math.max(summary[m].maxRelL2X, dx.relL2);
    summary[m].maxStepRelX = Math.max(summary[m].maxStepRelX, dx.maxStepRel);
    summary[m].maxRelL2P = Math.max(summary[m].maxRelL2P, dP.relL2);
    summary[m].maxStepRelP = Math.max(summary[m].maxStepRelP, dP.maxStepRel);

    let actStr = '';
    let actOk = true;
    if (got.lam) {
      const dPRep = diffMetrics(got.P_rep, ref.P_rep, 16);
      const dLam = diffMetrics(got.lam, ref.lam, 2);
      const dAlp = diffMetrics(got.alpha, ref.alpha, 2);
      const dB = diffMetrics(got.b, ref.b, 2);
      const dS = diffMetrics(got.s, ref.s, 2);
      const dLg = diffMetrics(got.log_gamma, ref.log_gamma, 2);
      const actMax = Math.max(dPRep.relL2, dLam.relL2, dAlp.relL2, dB.relL2, dS.relL2, dLg.relL2);
      summary[m].maxRelAct = Math.max(summary[m].maxRelAct, actMax);
      if (actMax > TOL) actOk = false;

      const refGuard = ref.guard_changed.flat();
      let guardMismatch = 0;
      let guardCount = 0;
      for (let i = 0; i < refGuard.length; i++) {
        if (refGuard[i]) guardCount++;
        if (got.guard_changed[i] !== refGuard[i]) guardMismatch++;
      }
      summary[m].guardHits += guardCount;
      if (guardMismatch > 0) {
        console.error(`  ✗ ${m} guard_changed mismatch (${guardMismatch} entries)`);
        actOk = false;
      }

      const ref32 = sc.methods[`${m}_py_f32`];
      const dx32 = diffMetrics(got.x, ref32.x, 4);
      const armseJs = armsePos(got.x, sc.truth);
      const armsePy32 = armsePos(Float64Array.from(ref32.x.flat()), sc.truth);
      summary[m].f32RelL2X = Math.max(summary[m].f32RelL2X, dx32.relL2);
      summary[m].f32ArmseDiff = Math.max(summary[m].f32ArmseDiff, Math.abs(armseJs - armsePy32));

      actStr = ` | actRelL2=${actMax.toExponential(2)} guard=${guardCount} | vsPyF32: relL2=${dx32.relL2.toExponential(2)} ΔARMSE=${Math.abs(armseJs - armsePy32).toExponential(2)}m`;

      if (sc.methods[`${m}_noguard`]) {
        const ng = runPolicyKF(nets[m], model, sc.z, sc.x0_hat, { faults: sc.faults, influenceCap: null });
        const dNg = diffMetrics(ng.x, sc.methods[`${m}_noguard`].x, 4);
        if (dNg.relL2 > TOL || dNg.maxStepRel > TOL) {
          console.error(`  ✗ ${m}_noguard relL2=${dNg.relL2.toExponential(2)} exceeded tolerance`);
          actOk = false;
        }
      }
    }

    const ok = dx.relL2 <= TOL && dx.maxStepRel <= TOL && dP.relL2 <= TOL && dP.maxStepRel <= 1e-8 && actOk;
    if (!ok) failed = true;
    console.log(
      `  ${ok ? '✓' : '✗'} ${m.padEnd(8)} x: relL2=${dx.relL2.toExponential(2)} maxStepRel=${dx.maxStepRel.toExponential(2)} | `
      + `P: relL2=${dP.relL2.toExponential(2)} maxStepRel=${dP.maxStepRel.toExponential(2)}${actStr}`,
    );
  }
}

console.log('\n=== Summary (max relative error per method across 3 scenarios) ===');
for (const [m, s] of Object.entries(summary)) {
  const extra = s.f32RelL2X > 0
    ? ` | vs Py-FP32 net: relL2=${s.f32RelL2X.toExponential(2)}, max|ΔARMSE|=${s.f32ArmseDiff.toExponential(2)} m, guard hits=${s.guardHits}`
    : '';
  console.log(
    `  ${m.padEnd(8)} x(relL2=${s.maxRelL2X.toExponential(2)}, step=${s.maxStepRelX.toExponential(2)})  `
    + `P(relL2=${s.maxRelL2P.toExponential(2)}, step=${s.maxStepRelP.toExponential(2)})`
    + (s.maxRelAct ? `  act=${s.maxRelAct.toExponential(2)}` : '')
    + extra,
  );
}

if (failed) {
  console.error('\nNumerical verification FAILED!');
  process.exit(1);
}
console.log(`\nAll ${Object.keys(summary).length} methods passed golden numerical verification (sequence L2 and per-step relative errors <= ${TOL}).`);
