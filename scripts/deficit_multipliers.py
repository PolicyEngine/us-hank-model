"""Spending and transfer multipliers by financing, household and curve slope.

    python scripts/deficit_multipliers.py           # solve, write the results
    python scripts/deficit_multipliers.py --check   # solve, fail if they differ

Writes results/deficit_multipliers.json, which docs/DEFICIT.md quotes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from us_hank import deficit

OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'deficit_multipliers.json'
SLOPES = (0.1, 0.03, 0.01, 0.003)
RUNS = (('spending', 'tax'), ('spending', 'debt'), ('transfer', 'debt'))
PERSISTENCE = 0.8


def compute() -> dict:
    rows = []
    for households in deficit.HOUSEHOLDS:
        for slope in SLOPES:
            for kind, financing in RUNS:
                r = deficit.shock(kind, 0.01, PERSISTENCE, financing,
                                  households=households, slope=slope)
                rows.append({
                    'households': households, 'slope': slope, 'kind': kind,
                    'financing': financing, 'multiplier': r['multiplier'],
                    'impact_parts': r['impact_parts'],
                    'inflation_impact_pp': float(r['pi'][0]),
                })
    return {'persistence': PERSISTENCE,
            'debt_persistence': deficit.DEBT_PERSISTENCE, 'rows': rows}


def differences(a, b, where='') -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k], f'{where}/{k}')]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b))
                for d in differences(x, y, f'{where}/{i}')]
    if isinstance(a, float) and isinstance(b, float):
        return [] if abs(a - b) <= 1e-4 else [f'{where}: {a} != {b}']
    return [] if a == b else [f'{where}: {a!r} != {b!r}']


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    doc = json.loads(json.dumps(compute()))
    if args.check:
        stale = differences(json.loads(OUTPUT.read_text()), doc)
        print('\n'.join(stale) or 'results/deficit_multipliers.json is current')
        return int(bool(stale))
    OUTPUT.write_text(json.dumps(doc, indent=1) + '\n')
    for r in doc['rows']:
        m = r['multiplier']
        print(f"{r['households']:9s}{r['slope']:<7}{r['kind']:9s}{r['financing']:5s}"
              + ''.join(f'{m[k]:8.3f}' for k in m))
    return 0


if __name__ == '__main__':
    sys.exit(main())
