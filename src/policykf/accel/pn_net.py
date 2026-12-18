"""PolyNav implementation of PolicyKF network (FP32 residual GRU gating): shared read-only parameter table with plain int64 candidate index state.

Source: PolyNav main e900125a examples/learned/recurrent_gate.py
(sha256 582600d5...ec62); formulas preserved line-for-line, adding only ``bank_from_nets``.
The mathematical reference remains core/net.py: this is an alternative forward evaluation executor, not used for training.
Coupled to actuator form: output transforms of the 5 heads (shifted_unit range, tanh bounds) mirror core/net.py;
update both together when modifying the network or heads, and run tests/test_pn_pair.py.
"""
# ruff: noqa: E501 -- kept line-for-line aligned with PolyNav example for diffing
from __future__ import annotations

import hashlib
import math

import numpy as np
import polynav as pn


@pn.array.array_function
def welford_statistics(x):
    # ATen 2.7 CUDA compute_stats: each lane reads 4 items sequentially, then merges at strides 16/8/4/2/1.
    # For widths 16/32/64 here, empty lane/warp merges are identities so zero-count terms are omitted.
    # Captures the same reduction order only; PN does not contract FMA by default, so no bit-identity claim vs ATen.
    width = x.shape[0]
    groups = width // 4
    if width % 4 == 0 and groups > 0 and groups <= 32 and groups & (groups-1) == 0:
        values = pn.reshape(x, (groups, 4))
        mean = pn.zeros((groups,), dtype=pn.get_dtype(x))
        m2 = pn.zeros((groups,), dtype=pn.get_dtype(x))
        for i in range(4):
            delta = values[:, i] - mean
            mean = mean + delta * (1./(i+1))
            m2 = m2 + delta * (values[:, i] - mean)
        count = 4
        offset = groups // 2
        while offset > 0:
            # cuWelfordCombine(dataB=current lane, dataA=right lane).
            delta = mean[:offset] - mean[offset:2*offset]
            mean = .5*mean[offset:2*offset] + .5*mean[:offset]
            m2 = m2[offset:2*offset] + m2[:offset] + delta*delta*count*.5
            count *= 2
            offset //= 2
        return mean[0], m2[0]/width
    # Other widths use standard online Welford without requiring CUDA vectorized fast-path alignment.
    mean = pn.asarray(0., dtype=pn.get_dtype(x))
    m2 = pn.asarray(0., dtype=pn.get_dtype(x))
    for i in range(width):
        delta = x[i] - mean
        mean = mean + delta*(1./(i+1))
        m2 = m2 + delta*(x[i]-mean)
    return mean, m2/width


@pn.array.array_function
def layer_norm(x, weights, candidate):
    mean, variance = welford_statistics(x)
    centered = x - mean
    # Inverse square root via existing power op; lowers to standard rsqrtf in CUDA FP32, matching ATen.
    return centered * ((variance + 1e-5)**-.5) * weights.weight[candidate] + weights.bias[candidate]


@pn.array.array_function
def linear(x, weights, candidate):
    return pn.array.matmul(weights.weight[candidate], x) + weights.bias[candidate]


@pn.array.array_function
def gru_cell(x, h, weights, candidate):
    width = h.shape[0]
    gi = pn.array.matmul(weights.weight_ih[candidate], x) + weights.bias_ih[candidate]
    gh = pn.array.matmul(weights.weight_hh[candidate], h) + weights.bias_hh[candidate]
    reset = pn.sigmoid(gi[:width] + gh[:width])
    update = pn.sigmoid(gi[width:2*width] + gh[width:2*width])
    new = pn.tanh(gi[2*width:] + reset * gh[2*width:])
    # ATen GRUCell forward FMA ordering; algebraically equivalent to (1-z)*n + z*h.
    return new + (h-new)*update


@pn.array.array_function
def shifted_unit(a):
    a = pn.clip(a, -30., 30.)
    return -pn.expm1(-a) * pn.sigmoid(a-5.)


@pn.array.array_function
def network(feat, hidden, weights, candidate):
    width = weights.width
    hs = []
    h = gru_cell(feat, hidden[:width], weights.cells[0], candidate)
    hs.append(h)
    representation = h
    for i in range(1, len(weights.cells)):
        normalized = layer_norm(representation, weights.norms[i-1], candidate)
        h = gru_cell(normalized, hidden[i*width:(i+1)*width], weights.cells[i], candidate)
        hs.append(h)
        representation = representation + h
    if len(weights.cells) > 1:
        representation = layer_norm(representation, weights.out_norm, candidate)
    lam = linear(representation, weights.head_lam, candidate)
    alpha = linear(representation, weights.head_alpha, candidate)
    db = linear(representation, weights.head_db, candidate)
    scale = linear(representation, weights.head_s, candidate)
    calibration = linear(pn.block([representation, feat]), weights.cal_first, candidate)
    calibration = calibration * pn.sigmoid(calibration)  # SiLU; no detach needed in forward pass.
    gamma = linear(calibration, weights.head_cal, candidate)
    return pn.Struct(log_lam=math.log(1e-3)*shifted_unit(lam),
                     log_alpha=math.log(1e3)*shifted_unit(alpha), db_unit=pn.tanh(db),
                     log_s=3.*pn.tanh(scale), log_gamma=3.*pn.tanh(gamma)), pn.block(hs)


def parameter_shapes(width=16, layers=2, features=23, outputs=(2, 2, 2, 2, 2), cal_hidden=32):
    """Host-side parameter schema; GRU gate order is reset/update/new."""
    shapes = {}
    for i in range(layers):
        prefix = 'gru' if i == 0 else f'gru_stack.{i-1}'
        shapes.update({prefix+'.weight_ih': (3*width, features if i == 0 else width),
                       prefix+'.weight_hh': (3*width, width),
                       prefix+'.bias_ih': (3*width,), prefix+'.bias_hh': (3*width,)})
        if i:
            shapes.update({f'gru_stack_ln.{i-1}.weight': (width,), f'gru_stack_ln.{i-1}.bias': (width,)})
    if layers > 1:
        shapes.update({'gru_out_ln.weight': (width,), 'gru_out_ln.bias': (width,)})
    for name, count in zip(('head_lam', 'head_alpha', 'head_db', 'head_s', 'head_cal'), outputs, strict=True):
        shapes[name+'.weight'] = (count, cal_hidden if name == 'head_cal' else width)
        shapes[name+'.bias'] = (count,)
    shapes.update({'cal_mlp.0.weight': (cal_hidden, width+features), 'cal_mlp.0.bias': (cal_hidden,)})
    return shapes


def small_weights(width=16, candidates=1, *, seed=17, identity=False, **kwargs):
    """Reproducible small weights; nonzero action heads exercise real feedback instead of nominal KF only."""
    rng = np.random.default_rng(seed)
    bank = {}
    for name, shape in parameter_shapes(width, **kwargs).items():
        if '_ln.' in name:
            a = np.full((candidates, *shape), 1. if name.endswith('weight') else 0., np.float32)
        else:
            bound = 1./math.sqrt(shape[-1] if len(shape) == 2 else width)
            a = rng.uniform(-bound, bound, (candidates, *shape)).astype(np.float32)
            if name.startswith('head_'):
                a *= 0. if identity else .05
        bank[name] = a
    return bank


def shared_weights(bank, width=16, *, layers=2, features=23, outputs=(2, 2, 2, 2, 2), cal_hidden=32):
    """Host adapter: hold a single C-order FP32 shared buffer per tensor without expanding along trajectories."""
    from polynav.native import SharedResource
    schema = parameter_shapes(width, layers, features, outputs, cal_hidden)
    if set(bank) != set(schema):
        raise ValueError('Weight keys must match network schema exactly')
    count = None
    resources = {}
    for name, shape in schema.items():
        a = np.asarray(bank[name])
        if a.dtype != np.float32 or a.ndim != len(shape)+1 or a.shape[1:] != shape or not np.isfinite(a).all():
            raise ValueError('Weight dtype/shape/finiteness mismatch: '+name)
        if count is not None and count != a.shape[0]:
            raise ValueError('All weights must share the same candidate axis length')
        count = a.shape[0]
        a = np.ascontiguousarray(a)
        digest = hashlib.sha256(a.tobytes()).hexdigest()
        resources[name] = SharedResource(a, data_identity='parameters.sha256:'+digest, name=name)
    def group(prefix, keys=('weight', 'bias')):
        return pn.Struct(**{key: resources[prefix+'.'+key] for key in keys})
    return pn.Struct(width=pn.static(width), candidates=pn.static(count),
                     cells=tuple(group('gru' if i == 0 else f'gru_stack.{i-1}',
                                       ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')) for i in range(layers)),
                     norms=tuple(group(f'gru_stack_ln.{i}') for i in range(layers-1)),
                     out_norm=group('gru_out_ln') if layers > 1 else pn.Struct(),
                     head_lam=group('head_lam'), head_alpha=group('head_alpha'),
                     head_db=group('head_db'), head_s=group('head_s'),
                     cal_first=group('cal_mlp.0'), head_cal=group('head_cal'))


def checkpoint_weights(path):
    """Optional host helper: convert checkpoint state_dict to a single-candidate bank without importing PolicyKF."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint.get('net', checkpoint))
    return {name: value.detach().cpu().numpy()[None].astype(np.float32)
            for name, value in state.items()}


def bank_from_nets(nets) -> dict[str, np.ndarray]:
    """Convert a list of PolicyKFNet instances to a candidate parameter bank {name: [C,...] float32} where candidate c is nets[c]."""
    states = [{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()} for net in nets]
    if any(s.keys() != states[0].keys() for s in states):
        raise ValueError('Candidate networks must have identical state_dict keys')
    return {k: np.ascontiguousarray(np.stack([s[k] for s in states]).astype(np.float32))
            for k in states[0]}
