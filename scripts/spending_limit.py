"""Find the largest spending shock the full model can solve.

    python scripts/spending_limit.py          # about two minutes
    python scripts/spending_limit.py --check  # recompute, compare

Solving for output given the shock fails near 2% of GDP. That alone could be
the solver. So this script fixes impact output and solves for the size of the
shock that produces it, stepping output up from a solved case. If the size
rises and then falls, the solutions that start from no shock stop at that
maximum. It does not rule out other solutions beyond the range followed here.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from sequence_jacobian.classes import ImpulseDict

from us_hank import model, nonlinear

OUT = Path(__file__).resolve().parents[1] / 'results/spending_limit.json'
T = 300
PERSISTENCE = 0.8
#: Impact output, share of steady-state output.
OUTPUTS = (0.0066, 0.0080, 0.0095, 0.0108, 0.0122, 0.0138, 0.0148, 0.0158,
           0.0170)
FIRST_SIZE = 0.0165
MEMORY = 9
MAX_ITERATIONS = 40


def solve(target, z, dag, Js, H_U, outputs, ss):
    """Paths of the unknowns and the size that give impact output ``target``."""
    names = list(model.UNKNOWNS)
    first_y = names.index('Y') * T
    zs, steps = [], []
    for _ in range(MAX_ITERATIONS):
        paths = dict(zip(names, z[:-1].reshape(len(names), T)))
        shock = z[-1] * PERSISTENCE ** np.arange(T)
        with contextlib.redirect_stdout(io.StringIO()):
            result = dag.impulse_nonlinear(
                ss, ImpulseDict({'G': shock, **paths}), outputs, Js=Js)
        error = max(np.max(np.abs(result[k])) for k in model.TARGETS)
        miss = target - z[first_y]
        if error < nonlinear.TOLERANCE and abs(miss) < 1e-9:
            return z
        update = H_U.apply(result)
        step = np.concatenate([np.asarray(update[k]) for k in names]
                              + [[miss / 2]])
        zs, steps = (zs + [z])[-MEMORY:], (steps + [step])[-MEMORY:]
        z = z + step
        if len(steps) > 1:
            dstep, dz = np.diff(steps, axis=0).T, np.diff(zs, axis=0).T
            z = z - (dz + dstep) @ np.linalg.lstsq(dstep, step, rcond=1e-10)[0]
    raise RuntimeError(f'no solution at impact output {target}: {error}')


def compute() -> dict:
    ss = model.solve_steady_state()
    dag, Js, H_U, outputs = nonlinear._prepare(ss, T)
    level, _ = nonlinear.solve('fiscal_spending',
                               FIRST_SIZE * PERSISTENCE ** np.arange(T), ss)
    start = np.concatenate([level[k] for k in model.UNKNOWNS] + [[FIRST_SIZE]])
    points = [(float(level['Y'][0]), start)]
    for target in OUTPUTS:
        (y, z), guess = points[-1], points[-1][1]
        if len(points) > 1:
            y0, z0 = points[-2]
            guess = z + (z - z0) * (target - y) / (y - y0)
        points.append((target, solve(target, guess, dag, Js, H_U, outputs, ss)))
    rows = [{'impact_output_pct': round(100 * y, 3),
             'size_pct_of_gdp': round(100 * float(z[-1]), 3)}
            for y, z in points[1:]]
    return {'generator': 'scripts/spending_limit.py',
            'persistence': PERSISTENCE, 'horizon_quarters': T, 'points': rows,
            'largest_size_pct_of_gdp': max(r['size_pct_of_gdp'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    new = compute()
    if not args.check:
        OUT.write_text(json.dumps(new, indent=1) + '\n')
        return
    old = json.loads(OUT.read_text())
    for a, b in zip(old['points'], new['points'], strict=True):
        for key in a:
            if abs(a[key] - b[key]) > 0.005:
                raise SystemExit(f'stale: {a} against {b}')
    print('up to date')


if __name__ == '__main__':
    main()
