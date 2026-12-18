/**
 * PolicyKF browser compute Web Worker (ES module).
 *
 * Loads and verifies W16/W32/W64 weights, runs single-trajectory evaluation (including optional
 * R-prior) and N-run Monte Carlo (1/30/100) off the main thread, reports progress periodically,
 * and handles cancellation requests without blocking the UI.
 */

import { buildScenario, generate, MAX_T_SLOW, mcSpec } from './scenario.js';
import { extractPpos, finiteOrNull, flatTo2D, trajectoryMetrics } from './metrics.js';
import { recoveryStats, summarize } from './stats.js';
import { sha256Hex } from './prng.js';
import { runKF } from './filters/kf.js';
import { runGPB1 } from './filters/gpb1.js';
import { createRPriorRunner } from './filters/rprior.js';
import { runAORKF } from './filters/aorkf.js';
import { runSSMKFS } from './filters/ssmkf.js';
import { runSWRKF } from './filters/swrkf.js';
import { runASTF } from './filters/astf.js';
import { loadPolicyKFNet } from './filters/policykf_net.js';
import { runPolicyKF } from './filters/policykf.js';

const nets = {};
let manifest = null;
let canceledJobId = null;

/** Yield one event-loop turn so cancel messages can arrive promptly. */
function yieldTick() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

async function initWeights(weightsBaseUrl) {
  const base = weightsBaseUrl.endsWith('/') ? weightsBaseUrl : weightsBaseUrl + '/';
  const resp = await fetch(base + 'manifest.json');
  if (!resp.ok) throw new Error(`manifest.json HTTP ${resp.status}`);
  manifest = await resp.json();

  const verified = [];
  for (const id of ['w16', 'w32', 'w64']) {
    const meta = manifest.models[id];
    const r = await fetch(base + meta.file);
    if (!r.ok) throw new Error(`${meta.file} HTTP ${r.status}`);
    const ab = await r.arrayBuffer();
    const sha = sha256Hex([new Uint8Array(ab)]);
    if (sha !== meta.sha256) {
      throw new Error(`SHA-256 mismatch for ${id}: ${sha.slice(0, 16)} !== ${meta.sha256.slice(0, 16)}`);
    }
    nets[id] = loadPolicyKFNet(meta, ab);
    verified.push({
      id,
      bytes: meta.bytes,
      n_params: meta.n_params,
      dtype: meta.dtype,
      sha256: meta.sha256,
      checkpoint_sha256: meta.checkpoint_sha256,
      passed: true,
    });
  }
  self.postMessage({ type: 'ready', verified });
}

function runOneMethod(methodId, model, z, x0Hat, faults, recordActions, influenceCap) {
  switch (methodId) {
    case 'w16':
    case 'w32':
    case 'w64':
      return runPolicyKF(nets[methodId], model, z, x0Hat, {
        faults,
        influenceCap: influenceCap ? Number(influenceCap) : null,
        prefR0Scale: true,
        recordActions,
      });
    case 'kf':
      return runKF(model, z, x0Hat, { faults });
    case 'gpb1':
      return runGPB1(model, z, x0Hat, { faults });
    case 'aorkf':
      return runAORKF(model, z, x0Hat, { faults });
    case 'ssmkf_s':
      return runSSMKFS(model, z, x0Hat, { faults });
    case 'swrkf':
      return runSWRKF(model, z, x0Hat, { faults });
    case 'astf':
      return runASTF(model, z, x0Hat, { faults });
    default:
      throw new Error(`Unknown method: ${methodId}`);
  }
}

/** Run R-prior in chunks (yielding every ~45 ms to post progress and check for cancellation). */
async function runRPriorAsync(model, z, x0Hat, faults, isCanceled, onStep) {
  const runner = createRPriorRunner(model, z, x0Hat, { faults });
  const tStart = performance.now();
  let lastYield = tStart;
  while (runner.step < runner.T) {
    if (isCanceled()) return { canceled: true };
    runner.stepOnce();
    const now = performance.now();
    if (now - lastYield >= 45 || runner.step === runner.T) {
      onStep(runner.step, runner.T, (now - tStart) / 1000);
      await yieldTick();
      lastYield = performance.now();
    }
  }
  return { canceled: false, out: runner.result(), seconds: (performance.now() - tStart) / 1000 };
}

function firstFaultT(sc) {
  if (!sc.faults || sc.faults.length === 0) return null;
  return Math.min(...sc.faults.map((f) => f.t));
}

function singlePosErr2(xFlat, truthFlat) {
  const T = truthFlat.length >> 2;
  const e2 = new Float64Array(T);
  for (let k = 0; k < T; k++) {
    const o = k * 4;
    const dx = truthFlat[o] - xFlat[o];
    const dy = truthFlat[o + 1] - xFlat[o + 1];
    e2[k] = dx * dx + dy * dy;
  }
  return e2;
}

async function runJob(msg) {
  const { jobId, spec, n, influenceCap } = msg;
  // R-prior runs only in single-run mode (N=1), never in Monte Carlo
  const methods = n > 1 ? msg.methods.filter((k) => k !== 'rprior') : msg.methods.slice();
  const excluded = n > 1 && msg.methods.includes('rprior') ? ['rprior'] : [];

  const tStart = performance.now();
  const isCanceled = () => canceledJobId === jobId;

  const sc0 = buildScenario(spec);
  const T = sc0.T;
  const hasFault = sc0.faults.length > 0;
  const faultT = firstFaultT(sc0);

  if (methods.includes('rprior') && T > MAX_T_SLOW) {
    throw new Error(`R-prior exceeds max step limit (${T} > ${MAX_T_SLOW})`);
  }

  // Place rprior last in single-run mode so fast methods display in the UI first
  const orderedMethods = methods.filter((k) => k !== 'rprior');
  if (methods.includes('rprior')) orderedMethods.push('rprior');

  const totalUnits = orderedMethods.length * n;
  let doneUnits = 0;

  const postProgress = (phaseKey, phaseParams = null, overrideDone = null, overrideTotal = null, overrideElapsed = null) => {
    const elapsed = overrideElapsed ?? (performance.now() - tStart) / 1000;
    const done = overrideDone ?? doneUnits;
    const total = overrideTotal ?? totalUnits;
    const fraction = Math.min(1, done / Math.max(total, 1));
    const eta = fraction >= 0.04 ? Math.max(0, elapsed / fraction - elapsed) : null;
    self.postMessage({
      type: 'progress',
      jobId,
      phaseKey,
      phaseParams,
      done,
      total,
      fraction,
      elapsed,
      eta,
    });
  };

  postProgress('phaseSingle');
  await yieldTick();

  const singleResults = {};
  const err2Map = {};
  const err2BaseMap = hasFault ? {} : null;
  const msPerStep = {};

  const pushSingleSnapshot = () => {
    self.postMessage({
      type: 'single',
      jobId,
      data: {
        digest: sc0.digest,
        T,
        results: singleResults,
        faults: sc0.faults,
        wall_seconds: (performance.now() - tStart) / 1000,
      },
    });
  };

  // ---- 1. Single run (i = 0, canvas scenario) ----
  for (const k of orderedMethods) {
    if (isCanceled()) {
      self.postMessage({ type: 'canceled', jobId });
      return;
    }

    // Push completed fast methods to the UI before starting slow R-prior
    if (k === 'rprior' && Object.keys(singleResults).length > 0) {
      pushSingleSnapshot();
    }

    try {
      let out, sec;
      if (k === 'rprior') {
        postProgress('phaseRprior', null, 0, T, 0);
        const r = await runRPriorAsync(
          sc0.model, sc0.z, sc0.x0_hat, sc0.faults, isCanceled,
          (step, tot, el) => postProgress('phaseRprior', null, step, tot, el),
        );
        if (r.canceled) {
          self.postMessage({ type: 'canceled', jobId });
          return;
        }
        out = r.out;
        sec = r.seconds;
      } else {
        const t0 = performance.now();
        out = runOneMethod(k, sc0.model, sc0.z, sc0.x0_hat, sc0.faults, true, influenceCap);
        sec = (performance.now() - t0) / 1000;
      }

      const ms = (sec * 1000) / T;
      msPerStep[k] = ms;

      const PforReport = out.P_rep || out.P;
      const { metrics, err, err2 } = trajectoryMetrics(out.x, sc0.truth, PforReport);
      const item = {
        ok: true,
        x: flatTo2D(out.x, 4),
        Ppos: extractPpos(PforReport),
        err: finiteOrNull(err),
        metrics,
        seconds: sec,
        ms_per_step: ms,
      };
      if (out.lam) {
        item.actions = {
          lam: flatTo2D(out.lam, 2),
          alpha: flatTo2D(out.alpha, 2),
          b: flatTo2D(out.b, 2),
          s: flatTo2D(out.s, 2),
          gamma: flatTo2D(out.gamma, 2),
        };
      }

      err2Map[k] = [err2];
      if (hasFault) {
        let outBase;
        if (k === 'rprior') {
          postProgress('phaseRpriorBase', null, 0, T, 0);
          const rb = await runRPriorAsync(
            sc0.model, sc0.z, sc0.x0_hat, [], isCanceled,
            (step, tot, el) => postProgress('phaseRpriorBase', null, step, tot, el),
          );
          if (rb.canceled) {
            self.postMessage({ type: 'canceled', jobId });
            return;
          }
          outBase = rb.out;
        } else {
          outBase = runOneMethod(k, sc0.model, sc0.z, sc0.x0_hat, [], false, influenceCap);
        }
        const e2b = singlePosErr2(outBase.x, sc0.truth);
        err2BaseMap[k] = [e2b];
        const rec = recoveryStats([err2], [e2b], faultT);
        item.recovery = {
          steps: rec.steps[0],
          W: rec.W,
          t: rec.t,
          recovered: rec.unrecovered === 0,
          curve: rec.curve,
        };
      }
      singleResults[k] = item;
    } catch (err) {
      singleResults[k] = { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
    doneUnits++;
    postProgress(n > 1 ? 'phaseSingleThenMc' : 'phaseSingle');
    await yieldTick();
  }

  pushSingleSnapshot();

  // ---- 2. Monte Carlo (i = 1 .. n - 1; excludes rprior) ----
  const okMethods = orderedMethods.filter((k) => k !== 'rprior' && singleResults[k] && singleResults[k].ok);
  if (n > 1 && okMethods.length > 0) {
    const scs = [sc0];
    for (let i = 1; i < n; i++) {
      if (isCanceled()) {
        self.postMessage({ type: 'canceled', jobId });
        return;
      }
      scs.push(generate(mcSpec(sc0.spec, i)));
    }

    let lastYield = performance.now();
    for (let i = 1; i < n; i++) {
      const sci = scs[i];
      for (const k of okMethods) {
        if (isCanceled()) {
          self.postMessage({ type: 'canceled', jobId });
          return;
        }
        const out = runOneMethod(k, sci.model, sci.z, sci.x0_hat, sci.faults, false, influenceCap);
        err2Map[k].push(singlePosErr2(out.x, sci.truth));
        if (hasFault) {
          const outB = runOneMethod(k, sci.model, sci.z, sci.x0_hat, [], false, influenceCap);
          err2BaseMap[k].push(singlePosErr2(outB.x, sci.truth));
        }
        doneUnits++;
        if (performance.now() - lastYield >= 30) {
          postProgress('phaseMc', { i: i + 1, n });
          await yieldTick();
          lastYield = performance.now();
        }
      }
    }
  }

  if (isCanceled()) {
    self.postMessage({ type: 'canceled', jobId });
    return;
  }

  // ---- 3. Summary statistics ----
  postProgress('phaseSummary');
  const mc = summarize(err2Map, msPerStep, hasFault ? err2BaseMap : null, faultT);
  const elapsed = (performance.now() - tStart) / 1000;
  Object.assign(mc, {
    n,
    digest: sc0.digest,
    T,
    fault_t: faultT,
    seeds: {
      noise: [sc0.spec.noise.seed, sc0.spec.noise.seed + n - 1],
      x0: [sc0.spec.x0_seed, sc0.spec.x0_seed + n - 1],
    },
    excluded,
    wall_seconds: elapsed,
  });

  self.postMessage({ type: 'done', jobId, mc, elapsed });
}

self.addEventListener('message', async (e) => {
  const msg = e.data;
  if (!msg) return;
  if (msg.type === 'cancel') {
    canceledJobId = msg.jobId;
    return;
  }
  if (msg.type === 'init') {
    try {
      await initWeights(msg.weightsBaseUrl);
    } catch (err) {
      self.postMessage({
        type: 'fatal',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }
  if (msg.type === 'run') {
    canceledJobId = null;
    try {
      await runJob(msg);
    } catch (err) {
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
});
