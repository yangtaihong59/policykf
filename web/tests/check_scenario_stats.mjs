/**
 * Scenario generation statistical cross-check: under identical parameters, compare JS (web/js/scenario.js)
 * against Python (web/tools/scenario_ref.py) on outlier rate, noise variance, bias duration, ghost rate,
 * Student-t heavy tails, and temporal/channel correlation coefficients, plus same-seed reproducibility.
 *
 * Usage:
 *   node web/tests/check_scenario_stats.mjs
 */

import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildScenario, generate, mcSpec, normalize } from '../js/scenario.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

const N = 300;
const T = 200;

const CASES = [
  {
    name: 'nominal',
    spec: { version: 2, mode: 'random_cv', T, traj_seed: 11, x0_seed: 11, noise: { seed: 1000, cards: {} }, faults: {}, manual: [] },
  },
  {
    name: 'outlier_shock',
    spec: {
      version: 2, mode: 'random_cv', T, traj_seed: 22, x0_seed: 22,
      noise: { seed: 2000, cards: { meas_outlier: { p: 0.10, kappa: 1000.0 }, proc_shock: { p: 0.05, kappa: 200.0 } } },
      faults: {}, manual: [],
    },
  },
  {
    name: 'bias_ghost',
    spec: {
      version: 2, mode: 'random_cv', T, traj_seed: 33, x0_seed: 33,
      noise: { seed: 3000, cards: { bias_step: { t_s: null, mag: 3.0, dir: 'random' }, ghost: { p_start: 0.02, k: 5, amp: 100.0 } } },
      faults: {}, manual: [],
    },
  },
  {
    name: 'student_t',
    spec: {
      version: 2, mode: 'random_cv', T, traj_seed: 44, x0_seed: 44,
      noise: { seed: 4000, cards: { student_t: { nu: 4.0, nu_proc: 0.0 } } },
      faults: {}, manual: [],
    },
  },
  {
    name: 'correlated',
    spec: {
      version: 2, mode: 'random_cv', T, traj_seed: 55, x0_seed: 55,
      noise: { seed: 5000, cards: { correlated: { rho_t: 0.5, rho_xy: 0.7 } } },
      faults: {}, manual: [],
    },
  },
];

function measureJs(spec) {
  const norm = normalize(spec);
  let nOut = 0, nProc = 0, nBias = 0, nGhost = 0, total = 0;
  let sumVx = 0, sumVx2 = 0, sumVy = 0, sumVy2 = 0, sumVxy = 0;
  let lagNum = 0, lagDen = 0;
  let sumShiftMag = 0;

  for (let i = 0; i < N; i++) {
    const sc = generate(mcSpec(norm, i));
    let biasDx = 0, biasDy = 0, biasCnt = 0;
    for (let k = 0; k < sc.T; k++) {
      const vx = sc.z[k * 2] - sc.truth[k * 4];
      const vy = sc.z[k * 2 + 1] - sc.truth[k * 4 + 1];
      sumVx += vx; sumVx2 += vx * vx;
      sumVy += vy; sumVy2 += vy * vy;
      sumVxy += vx * vy;
      if (k > 0) {
        const pvx = sc.z[(k - 1) * 2] - sc.truth[(k - 1) * 4];
        lagNum += vx * pvx;
        lagDen += pvx * pvx;
      }
      if (sc.labels.outlier[k]) nOut++;
      if (sc.labels.proc[k]) nProc++;
      if (sc.labels.bias[k]) {
        nBias++;
        if (!sc.labels.ghost[k]) { biasDx += vx; biasDy += vy; biasCnt++; }
      }
      if (sc.labels.ghost[k]) nGhost++;
      total++;
    }
    if (biasCnt > 0) sumShiftMag += Math.hypot(biasDx / biasCnt, biasDy / biasCnt);
  }
  const mx = sumVx / total, my = sumVy / total;
  const varX = sumVx2 / total - mx * mx;
  const varY = sumVy2 / total - my * my;
  const corrXY = (sumVxy / total - mx * my) / Math.sqrt(Math.max(varX * varY, 1e-30));
  return {
    outlier_rate: nOut / total,
    proc_rate: nProc / total,
    bias_rate: nBias / total,
    ghost_rate: nGhost / total,
    var_x: varX,
    var_y: varY,
    corr_xy: corrXY,
    lag1_x: lagNum / Math.max(lagDen, 1e-30),
    bias_mag: sumShiftMag / N,
  };
}

const pyCode = `
import json, sys, numpy as np
sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'src'))})
sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'python'))})
sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'web', 'tools'))})
import scenario_ref as S
cases = json.loads(sys.argv[1])
N = int(sys.argv[2])
out = {}
for c in cases:
    norm = S.normalize(c['spec'])
    n_out = n_proc = n_bias = n_ghost = total = 0
    vs = []
    lag_num = lag_den = 0.0
    mags = []
    for i in range(N):
        sc = S.generate(S.mc_spec(norm, i))
        v = sc['z'] - sc['truth'][:, :2]
        vs.append(v)
        lag_num += float(np.sum(v[1:, 0] * v[:-1, 0]))
        lag_den += float(np.sum(v[:-1, 0] ** 2))
        lab = sc['labels']
        n_out += int(lab['outlier'].sum())
        n_proc += int(lab['proc'].sum())
        n_bias += int(lab['bias'].sum())
        n_ghost += int(lab['ghost'].sum())
        total += sc['T']
        sel = lab['bias'] & (~lab['ghost'])
        if sel.any():
            mags.append(float(np.linalg.norm(v[sel].mean(axis=0))))
    V = np.vstack(vs)
    vx, vy = V[:, 0], V[:, 1]
    out[c['name']] = dict(
        outlier_rate=n_out / total,
        proc_rate=n_proc / total,
        bias_rate=n_bias / total,
        ghost_rate=n_ghost / total,
        var_x=float(np.var(vx)),
        var_y=float(np.var(vy)),
        corr_xy=float(np.corrcoef(vx, vy)[0, 1]),
        lag1_x=lag_num / max(lag_den, 1e-30),
        bias_mag=float(np.mean(mags)) if mags else 0.0,
    )
print(json.dumps(out))
`;

const pyRaw = execFileSync('python3', ['-c', pyCode, JSON.stringify(CASES), String(N)], { encoding: 'utf8' });
const pyStats = JSON.parse(pyRaw);

let failed = false;

function check(label, jsV, pyV, tolAbs, tolRel = 0) {
  const diff = Math.abs(jsV - pyV);
  const thr = Math.max(tolAbs, tolRel * Math.max(Math.abs(pyV), 1e-12));
  const ok = diff <= thr;
  if (!ok) failed = true;
  console.log(`  ${ok ? '✓' : '✗'} ${label.padEnd(14)} JS=${jsV.toFixed(4).padStart(10)}  Py=${pyV.toFixed(4).padStart(10)}  |Δ|=${diff.toFixed(4)} (≤ ${thr.toFixed(4)})`);
}

for (const c of CASES) {
  const js = measureJs(c.spec);
  const py = pyStats[c.name];
  console.log(`\n=== Statistical check: ${c.name} (N=${N}, T=${T}) ===`);
  if (c.name === 'nominal') {
    check('var_x', js.var_x, py.var_x, 3.0, 0.03);
    check('var_y', js.var_y, py.var_y, 3.0, 0.03);
    check('corr_xy', js.corr_xy, py.corr_xy, 0.03);
    check('lag1_x', js.lag1_x, py.lag1_x, 0.03);
  } else if (c.name === 'outlier_shock') {
    check('outlier_rate', js.outlier_rate, py.outlier_rate, 0.01);
    check('proc_rate', js.proc_rate, py.proc_rate, 0.008);
    check('var_x', js.var_x, py.var_x, 0, 0.08);
    check('var_y', js.var_y, py.var_y, 0, 0.08);
  } else if (c.name === 'bias_ghost') {
    check('bias_rate', js.bias_rate, py.bias_rate, 1e-12);
    check('ghost_rate', js.ghost_rate, py.ghost_rate, 0.012);
    check('bias_mag(m)', js.bias_mag, py.bias_mag, 1.5);
  } else if (c.name === 'student_t') {
    check('outlier_rate', js.outlier_rate, py.outlier_rate, 0.008);
    check('var_x', js.var_x, py.var_x, 0, 0.08);
    check('var_y', js.var_y, py.var_y, 0, 0.08);
  } else if (c.name === 'correlated') {
    check('corr_xy', js.corr_xy, py.corr_xy, 0.03);
    check('lag1_x', js.lag1_x, py.lag1_x, 0.03);
    check('var_x', js.var_x, py.var_x, 0, 0.06);
  }
}

// Reproducibility check
const a = buildScenario(CASES[1].spec);
const b = buildScenario(CASES[1].spec);
const same = a.digest === b.digest
  && a.truth.every((v, i) => v === b.truth[i])
  && a.z.every((v, i) => v === b.z[i])
  && a.x0_hat.every((v, i) => v === b.x0_hat[i]);
console.log(`\n${same ? '✓' : '✗'} Same-seed JS scenario is bit-for-bit reproducible (digest=${a.digest})`);
if (!same) failed = true;

if (failed) {
  console.error('\nScenario statistical cross-check FAILED!');
  process.exit(1);
}
console.log('\nAll scenario statistical and reproducibility checks passed.');
