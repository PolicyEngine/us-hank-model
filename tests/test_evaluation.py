"""results/evaluation.json covers the contract and says what it must say.

The values themselves are recomputed by
``python scripts/build_evaluation.py --check``, which CI runs.
"""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# us-hank rows of PolicyEngine/macro evaluation/registry.json, set 24 Dec 2026.
REGISTRY = {
    'beta_calibrated': 'held_out',
    'chi1_calibrated': 'held_out',
    'vphi_calibrated': 'held_out',
    'impact_consumption_paper': 'held_out',
    'spending_multiplier_impact': 'held_out',
    'mpc_500_quarterly': 'held_out',
    'grid_refinement_max_change': 'internal_check',
    'linear_vs_nonlinear_output': 'internal_check',
    'steady_state_targets': 'calibration_target',
}


# Benchmark numbers fixed in the same registry. A change there is a change here.
BENCHMARKS = {
    'beta_calibrated': {'kind': 'point', 'value': 0.976, 'printed': '0.976'},
    'chi1_calibrated': {'kind': 'point', 'value': 6.416, 'printed': '6.416'},
    'vphi_calibrated': {'kind': 'point', 'value': 2.073, 'printed': '2.073'},
    'impact_consumption_paper': {'kind': 'point', 'value': 0.86},
    'spending_multiplier_impact': {'kind': 'range', 'low': 0.6, 'high': 1.0},
    'mpc_500_quarterly': {'kind': 'range', 'low': 0.15, 'high': 0.25},
}


@pytest.fixture(scope='module')
def script():
    spec = importlib.util.spec_from_file_location(
        'build_evaluation', ROOT / 'scripts' / 'build_evaluation.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def doc():
    return json.loads((ROOT / 'results' / 'evaluation.json').read_text())


def test_every_registered_check_is_present_once_with_its_role(doc):
    assert doc['schema'] == 1 and doc['model_id'] == 'us-hank'
    assert len(doc['checks']) == len(REGISTRY)
    assert {c['id']: c['role'] for c in doc['checks']} == REGISTRY


def test_benchmarks_equal_the_registry(doc):
    for c in doc['checks']:
        want = BENCHMARKS.get(c['id'], {'kind': 'none'})
        for k in ('kind', 'value', 'low', 'high', 'printed'):
            assert c['benchmark'].get(k) == want.get(k), (c['id'], k)


def test_held_out_benchmarks_carry_a_source_that_was_opened(doc):
    for c in doc['checks']:
        b = c['benchmark']
        if c['role'] != 'held_out':
            assert b['kind'] == 'none', c['id']
            continue
        for k in ('source', 'locator', 'url', 'quote', 'opened'):
            assert b[k], (c['id'], k)
        assert len(b['quote'].split()) <= 15, c['id']
        if b['kind'] == 'range':
            assert b['low'] < b['high'], c['id']
        else:
            assert b['value'] is not None, c['id']


def test_a_missing_value_is_explained(doc):
    for c in doc['checks']:
        assert c['note'] and c['unit'], c['id']
        if c['value'] is None:
            assert c['note'].startswith('Not computed'), c['id']


def test_cited_tests_exist(doc):
    for c in doc['checks']:
        test = c['evidence']['test']
        if test is None:
            assert c['value'] is None, c['id']
            continue
        path, name = test.split('::')
        assert f'def {name}(' in (ROOT / path).read_text(), c['id']


def test_check_mode_detects_a_changed_value_or_note(script, doc):
    assert script.differences(doc, doc) == []
    for field, new in (('value', doc['checks'][0]['value'] * 1.001),
                       ('note', 'edited')):
        changed = copy.deepcopy(doc)
        changed['checks'][0][field] = new
        assert len(script.differences(doc, changed)) == 1
    fewer = copy.deepcopy(doc)
    fewer['checks'].pop()
    assert script.differences(doc, fewer)
