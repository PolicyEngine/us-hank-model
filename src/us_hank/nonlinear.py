"""The full (nonlinear) response to a shock, where ``model.shock`` is linear.

``model.shock`` multiplies a shock by a fixed Jacobian, so its answer is
first-order. For a government-spending rise of 1% of GDP that is 30% too low.
``shock_nonlinear`` solves the same model, with the same unknowns and targets,
without that approximation. It takes the same arguments, returns the same keys
and is opt-in; ``model.shock`` is unchanged.

The toolkit's own solver corrects its guess with the steady-state Jacobian at
every step. That converges slowly for large shocks and stops, unconverged, at
2% of GDP. The loop here takes the same step and combines it with the last few
(Anderson acceleration). It solves the same equations to the same tolerance,
so where both converge they agree.

This is a perfect-foresight transition: the shock is a surprise in quarter 0
and its whole path is known from then on. There is no aggregate risk.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
from sequence_jacobian.classes import FactoredJacobianDict, ImpulseDict

from us_hank import model

#: Largest error allowed in any target, as in the toolkit.
TOLERANCE = 1e-8
MAX_ITERATIONS = 40
#: Past steps combined at each iteration.
MEMORY = 6

_PERCENT_OF_SS = ('Y', 'C', 'I', 'w', 'N')
_LEVEL = ('pi', 'r', 'tax', 'i')
_CACHE: dict = {}


def _prepare(ss, T):
    """Block Jacobians and the factored one for the unknowns; both depend only
    on the steady state."""
    key = (id(ss), T)
    if key not in _CACHE:
        _, dag = model.build_models()
        inputs = list(model.EXOGENOUS) + list(model.UNKNOWNS)
        outputs = set(model.TARGETS) | {
            v for v in _PERCENT_OF_SS + _LEVEL + ('goods_mkt',)
            if v not in model.UNKNOWNS}
        Js = dag.partial_jacobians(ss, inputs, outputs, T)
        H_U = dag.jacobian(ss, model.UNKNOWNS, model.TARGETS, T, Js)
        # Keep ss alive so that its id cannot be reused.
        _CACHE[key] = (ss, dag, Js, FactoredJacobianDict(H_U, T), sorted(outputs))
    return _CACHE[key][1:]


def solve(kind: str, path, ss=None) -> tuple[dict, int]:
    """Level deviations of every reported variable along ``path``, a sequence
    of level changes in the driving variable, and the iterations used."""
    if kind not in model.SHOCK_KINDS:
        raise ValueError(f'unknown shock kind {kind!r}; available: '
                         f'{sorted(model.SHOCK_KINDS)}')
    path = np.asarray(path, dtype=float)
    if path.ndim != 1 or not np.isfinite(path).all():
        raise ValueError('path must be a one-dimensional sequence of finite numbers')
    if ss is None:
        ss = model.solve_steady_state()
    T = len(path)
    dag, Js, H_U, outputs = _prepare(ss, T)
    shock = ImpulseDict({model.SHOCK_KINDS[kind]: path})
    unknowns = list(model.UNKNOWNS)

    def split(x):
        return ImpulseDict(dict(zip(unknowns, x.reshape(len(unknowns), T))))

    x = np.zeros(len(unknowns) * T)
    xs, steps = [], []
    for iteration in range(1, MAX_ITERATIONS + 1):
        # The toolkit's inner solvers print every step and take no off switch.
        with contextlib.redirect_stdout(io.StringIO()):
            result = dag.impulse_nonlinear(ss, shock | split(x), outputs, Js=Js)
        errors = {k: float(np.max(np.abs(result[k]))) for k in model.TARGETS}
        if not all(np.isfinite(e) for e in errors.values()):
            break
        if max(errors.values()) < TOLERANCE:
            found = {k: np.asarray(result[k]) for k in outputs}
            return found | {k: np.asarray(v) for k, v in split(x).items()}, iteration
        update = H_U.apply(result)
        step = np.concatenate([np.asarray(update[k]) for k in unknowns])
        xs.append(x)
        steps.append(step)
        xs, steps = xs[-MEMORY:], steps[-MEMORY:]
        x = x + step
        if len(steps) > 1:
            dstep = np.diff(steps, axis=0).T
            dx = np.diff(xs, axis=0).T
            weights = np.linalg.lstsq(dstep, step, rcond=1e-10)[0]
            x = x - (dx + dstep) @ weights
    raise RuntimeError(
        f'no nonlinear solution found for this {kind} shock after {iteration} '
        f'iterations; largest errors {errors}. The shock may be too large.')


def shock_nonlinear(kind: str, size: float, persistence: float, T: int = 300,
                    ss=None) -> dict:
    """``model.shock`` without the linear approximation.

    Arguments, keys and units are those of ``model.shock``. Responses do not
    scale with ``size``, and a rise and a cut are not mirror images. Raises
    ``RuntimeError`` instead of returning an unconverged path.

    Two more keys: ``iterations``, and ``goods_market_error``, the largest
    miss in the goods market, which the solver does not target.
    """
    if ss is None:
        ss = model.solve_steady_state()
    path = size * persistence ** np.arange(T)
    level, iterations = solve(kind, path, ss)
    out = {
        'shock': path,
        'shock_input': model.SHOCK_KINDS[kind],
        'shock_pct_of_ss': 100 * path / float(ss[model.SHOCK_KINDS[kind]]),
        'units': model.SHOCK_UNITS[kind]['units'],
    }
    for v in _PERCENT_OF_SS:
        out[v] = 100 * level[v] / float(ss[v])
    for v in _LEVEL:
        out[v] = 100 * level[v]
    kept = [(1 - float(ss['tax']) - level['tax']), (float(ss['w']) + level['w']),
            (float(ss['N']) + level['N'])]
    before = (1 - float(ss['tax'])) * float(ss['w']) * float(ss['N'])
    out['labour_income_post_tax'] = 100 * (kept[0] * kept[1] * kept[2] / before - 1)
    out['iterations'] = iterations
    out['goods_market_error'] = float(np.max(np.abs(level['goods_mkt'])))
    return out
