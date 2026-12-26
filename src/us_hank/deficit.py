"""Opt-in variant: debt-financed spending and transfers. NOT the default.

In the published model (``us_hank.model``) government debt is fixed, so every
spending rise is paid for by the labour tax in the same quarter. This module
adds two things to that DAG and changes nothing else:

* government debt ``Bg`` may move, following the rule of Auclert, Rognlie and
  Straub (2025) already in ``us_hank.fiscal_2025``: debt rises one for one with
  the new spending and is paid back at rate ``1 - debt_persistence`` a quarter;
* a transfer ``Tr``, the same amount to every household each quarter (zero in
  the steady state).

The labour tax closes the budget::

    tax * w * N = (1 + r) * Bg(-1) + G + Tr - Bg

With ``financing='tax'`` debt stays fixed and a spending shock reproduces
``us_hank.model.shock``; a test checks that.

Read this before using a number. The spending multiplier depends mostly on
how strongly prices and wages react to demand (``slope``, the paper's 0.1 by
default for both Phillips curves), because that decides how far the Taylor
rule raises the real rate. The transfer multiplier is negative at every slope
tried: later labour taxes raise wage claims at once and more public debt
raises the real rate, so investment falls and consumption rises little or
falls. The evidence on transfers is of positive multipliers. Do not use this model to
score a transfer. See docs/DEFICIT.md.
"""

from __future__ import annotations

import numpy as np
from sequence_jacobian import combine, create_model, simple
from sequence_jacobian.examples import two_asset as ta

from us_hank import beta_het as _beta_het
from us_hank import model as _model
from us_hank.fiscal_2025 import PUBLISHED_CALIBRATION

KINDS = {'spending': 'G', 'transfer': 'Tr'}
FINANCING = ('debt', 'tax')
HOUSEHOLDS = ('default', 'beta_het')
#: Share of extra debt still outstanding a quarter later (ARS 2025, Table 1).
DEBT_PERSISTENCE = PUBLISHED_CALIBRATION.debt_persistence

_CACHE: dict = {}


def income(e_grid, tax, w, N, Tr):
    """The toolkit's income block plus a transfer paid equally to everyone."""
    z_grid = (1 - tax) * w * N * e_grid + Tr
    return z_grid


@simple
def fiscal(r, w, N, G, Bg, Tr):
    """The toolkit's fiscal block with debt allowed to change."""
    tax = ((1 + r) * Bg(-1) + G + Tr - Bg) / (w * N)
    return tax


def build_model(households: str = 'default'):
    """The published DAG with this module's income and fiscal blocks."""
    if households not in HOUSEHOLDS:
        raise ValueError(f"households must be one of {HOUSEHOLDS}, not {households!r}")
    key = ('model', households)
    if key not in _CACHE:
        if households == 'default':
            household = ta.hh.add_hetinputs([income, ta.make_grids])
        else:
            household = _beta_het.hh_beta.add_hetinputs(
                [income, _beta_het.make_grids_beta])
        production = combine([ta.labor, ta.investment]).solved(
            unknowns={'Q': 1., 'K': 10.}, targets=['inv', 'val'],
            solver='broyden_custom')
        _CACHE[key] = create_model(
            [household, ta.pricing_solved, ta.arbitrage_solved, production,
             ta.dividend, ta.taylor, fiscal, ta.share_value, ta.finance,
             ta.wage, ta.union, _model.mkt_clearing],
            name=f'Two-Asset HANK, public debt, {households} households')
    return _CACHE[key]


def solve(households: str = 'default', slope: float | None = None, T: int = 300):
    """``(ss, jacobian)`` of the variant, cached.

    The steady state is the published one: the transfer is zero and debt is at
    its calibrated level. ``slope`` replaces ``kappap`` and ``kappaw``, which
    do not enter a zero-inflation steady state or the household problem, so
    the household Jacobian is computed once per household type and reused.
    """
    slope = _model.PRODUCTION_CALIBRATION['kappap'] if slope is None else float(slope)
    if slope <= 0:
        raise ValueError("slope must be positive")
    m = build_model(households)
    key = ('jac', households, slope, T)
    if key not in _CACHE:
        base = (_model if households == 'default' else _beta_het).solve_steady_state()
        ss = m.steady_state({**base.toplevel, 'Tr': 0., 'kappap': slope, 'kappaw': slope})
        inputs = ['G', 'Tr', 'Bg']
        hh_key = ('hh', households, T)
        if hh_key not in _CACHE:
            partial = m.partial_jacobians(ss, _model.UNKNOWNS + inputs, T=T)
            _CACHE[hh_key] = {'hh': partial['hh']}
        jac = m.solve_jacobian(ss, _model.UNKNOWNS, _model.TARGETS, inputs, T=T,
                               Js=_CACHE[hh_key])
        _CACHE[key] = (ss, jac)
    return _CACHE[key]


def debt_path(need: np.ndarray, persistence: float = DEBT_PERSISTENCE) -> np.ndarray:
    """Change in debt when each quarter's ``need`` is borrowed and the stock
    decays at ``persistence``."""
    if not 0 <= persistence < 1:
        raise ValueError("debt_persistence must be in [0, 1)")
    out = np.zeros(len(need))
    last = 0.
    for t, x in enumerate(need):
        last = persistence * last + x
        out[t] = last
    return out


def shock(kind: str, size: float = 0.01, persistence: float = 0.8,
          financing: str = 'debt', debt_persistence: float = DEBT_PERSISTENCE,
          households: str = 'default', slope: float | None = None,
          T: int = 300) -> dict:
    """First-order responses to a spending or transfer shock.

    ``size`` is a share of steady-state quarterly output, 0.01 for 1%. ``Y``,
    ``C`` and ``I`` are % deviations from steady state; ``pi``, ``i`` and
    ``tax`` are percentage points (quarterly rates for the first two);
    ``debt`` is in % of steady-state quarterly output. ``multiplier`` gives
    cumulative output over cumulative spending or transfers, undiscounted, on
    impact and over 4 and 20 quarters.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; available: {sorted(KINDS)}")
    if financing not in FINANCING:
        raise ValueError(f"financing must be one of {FINANCING}, not {financing!r}")
    if not 0 <= persistence < 1:
        raise ValueError("persistence must be in [0, 1)")
    if size == 0:
        raise ValueError("size must not be zero")
    ss, jac = solve(households, slope, T)
    path = size * persistence ** np.arange(T)
    debt = debt_path(path, debt_persistence) if financing == 'debt' else np.zeros(T)

    def response(name):
        return jac[name][KINDS[kind]] @ path + jac[name]['Bg'] @ debt

    level = {v: response(v) for v in ('Y', 'C', 'I')}
    out = {v: 100 * x / float(ss[v]) for v, x in level.items()}
    for v in ('pi', 'i', 'tax', 'goods_mkt'):
        out[v] = 100 * response(v)
    out['debt'] = 100 * debt
    out['shock'] = path
    out['multiplier'] = {
        name: float(level['Y'][:n].sum() / path[:n].sum())
        for name, n in (('impact', 1), ('year_1', 4), ('five_years', 20))}
    # What moves output on impact, per unit of spending or transfers.
    out['impact_parts'] = {
        v: float(level[v][0] / path[0]) for v in ('C', 'I')}
    return out
