"""How much do impact responses move when the household grids are doubled?

    python scripts/grid_refinement.py           # solve, write the results file
    python scripts/grid_refinement.py --check   # solve, fail if it differs

Re-solves the steady state (beta and chi1 again calibrated to the same
targets) and the general-equilibrium Jacobian on finer grids, and compares the
impact responses of output, consumption and investment with the production
grid's. "Doubled" is twice the points on each household grid: liquid assets
nB, illiquid assets nA and the constraint multiplier nK. The income process
keeps its three states, because more states would change the process itself.

The target is a change below 1%. It is not met. The script says so and still
exits with 0: a miss is a finding about the published grid, recorded in
results/grid_refinement.json and by a strict expected failure in
tests/test_grid_refinement.py. ``--check`` fails only if the file is stale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from us_hank import model

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'grid_refinement.json'
TARGET = 0.01
REL_TOL = 1e-4
T = 300
VARIABLES = ('Y', 'C', 'I')
SHOCKS = {
    'monetary': (-0.0025, model.REFERENCE_MONETARY_PERSISTENCE),
    'fiscal_spending': (0.01, 0.8),
    'productivity': (0.01, 0.9),
}
PRODUCTION = {k: model.PRODUCTION_CALIBRATION[k] for k in ('nB', 'nA', 'nK')}
CASES = {
    'production': PRODUCTION,
    'all_doubled': {k: 2 * n for k, n in PRODUCTION.items()},
    'liquid_doubled': {**PRODUCTION, 'nB': 2 * PRODUCTION['nB']},
    'illiquid_doubled': {**PRODUCTION, 'nA': 2 * PRODUCTION['nA']},
    'illiquid_quadrupled': {**PRODUCTION, 'nA': 4 * PRODUCTION['nA']},
}


def solve(grids: dict) -> dict:
    ss_model, dag = model.build_models()
    calibrated = ss_model.solve_steady_state(
        {**model.PRODUCTION_CALIBRATION, **grids},
        unknowns={'beta': 0.976, 'chi1': 6.5},
        targets={'asset_mkt': 0., 'B': 'Bh'}, solver='broyden_custom')
    ss = dag.steady_state(calibrated)
    G = dag.solve_jacobian(ss, model.UNKNOWNS, model.TARGETS, model.EXOGENOUS,
                           T=T)
    impact = {}
    for kind, (size, rho) in SHOCKS.items():
        irf = model.shock(kind, size, rho, T=T, ss=ss, G_jac=G)
        impact[kind] = {v: float(irf[v][0]) for v in VARIABLES}
    flip = brentq(lambda rho: float(G['i']['rstar'][0] @ rho ** np.arange(T)),
                  0.6, 0.9)
    return {'grids': grids, 'beta': float(ss['beta']),
            'chi1': float(ss['chi1']), 'impact_pct': impact,
            'policy_rate_sign_change_persistence': float(flip)}


def changes(base: dict, other: dict) -> dict:
    """Relative change of each impact response against ``base``."""
    return {k: {v: other['impact_pct'][k][v] / base['impact_pct'][k][v] - 1
                for v in VARIABLES} for k in SHOCKS}


def largest(change: dict) -> float:
    return max(abs(x) for by_var in change.values() for x in by_var.values())


def build() -> dict:
    cases = {name: solve(grids) for name, grids in CASES.items()}
    base = cases['production']
    for name, case in cases.items():
        if name != 'production':
            case['relative_change'] = changes(base, case)
            case['largest_change'] = largest(case['relative_change'])
    worst = cases['all_doubled']['largest_change']
    return {'generator': 'scripts/grid_refinement.py', 'target': TARGET,
            'largest_change': worst, 'target_met': bool(worst < TARGET),
            'shocks': {k: {'size': s, 'persistence': r}
                       for k, (s, r) in SHOCKS.items()},
            'cases': cases}


def same(a, b) -> bool:
    """Equal, with numbers compared to REL_TOL (1e-6 near zero)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= max(REL_TOL * abs(a), 1e-6)
    return a == b


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='fail if the committed file differs')
    args = parser.parse_args(argv)
    # Round trip, so --check compares like with like.
    doc = json.loads(json.dumps(build()))
    print('RESULT ' + json.dumps(doc))
    if not doc['target_met']:
        print(f"::warning::Grid doubling moves an impact response by "
              f"{doc['largest_change']:.1%}; the target is {TARGET:.0%}")
    if args.check:
        ok = same(json.loads(OUTPUT.read_text()), doc)
        print('grid_refinement.json is '
              + ('up to date' if ok else 'stale'), file=sys.stderr)
        return 0 if ok else 1
    OUTPUT.write_text(json.dumps(doc, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
