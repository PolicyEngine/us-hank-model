"""The grid-refinement gate, read from results/grid_refinement.json.

CI recomputes that file with ``python scripts/grid_refinement.py --check``.
"""
import json
from pathlib import Path

import pytest

from us_hank import model

ROOT = Path(__file__).resolve().parents[1]
TARGET = 0.01


@pytest.fixture(scope='module')
def doc():
    return json.loads((ROOT / 'results' / 'grid_refinement.json').read_text())


@pytest.mark.xfail(strict=True, reason=(
    'Known miss: doubling the household grids moves the impact output '
    'response to a spending shock by about 6%, and the monetary responses by '
    'about 2%. The published 70-point illiquid grid causes '
    'most of it (liquid grid alone: 2.7%).'))
def test_impact_responses_move_by_less_than_one_percent(doc):
    """Strict: if a change to the grids meets the target, this fails as an
    unexpected pass and the mark must be removed."""
    assert doc['largest_change'] < TARGET


def test_the_file_reports_the_miss_and_its_own_numbers(doc):
    assert doc['target'] == TARGET
    assert doc['target_met'] is (doc['largest_change'] < TARGET)
    base = doc['cases']['production']
    assert base['grids'] == {k: model.PRODUCTION_CALIBRATION[k]
                             for k in ('nB', 'nA', 'nK')}
    doubled = doc['cases']['all_doubled']
    assert doubled['grids'] == {k: 2 * n for k, n in base['grids'].items()}
    recomputed = [abs(doubled['impact_pct'][s][v] / x - 1)
                  for s, by_var in base['impact_pct'].items()
                  for v, x in by_var.items()]
    assert len(recomputed) == 9
    assert doc['largest_change'] == pytest.approx(max(recomputed), rel=1e-9)


def test_the_illiquid_grid_is_the_main_cause(doc):
    """Doubling it alone gives nearly the whole change."""
    alone = doc['cases']['illiquid_doubled']['largest_change']
    assert alone == pytest.approx(doc['largest_change'], rel=0.1)
    liquid = doc['cases']['liquid_doubled']['largest_change']
    assert liquid == pytest.approx(0.027, abs=1e-3)
    assert alone > 2 * liquid


def test_evaluation_file_carries_the_same_number(doc):
    ev = json.loads((ROOT / 'results' / 'evaluation.json').read_text())
    row = next(c for c in ev['checks']
               if c['id'] == 'grid_refinement_max_change')
    assert row['value'] == pytest.approx(doc['largest_change'], rel=1e-6)
