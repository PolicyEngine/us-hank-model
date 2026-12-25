"""The opt-in debt-financing variant (us_hank.deficit)."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from us_hank import deficit, fiscal_2025, model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / 'results' / 'deficit_multipliers.json').read_text())
RHO = 0.8


def test_debt_follows_the_published_rule():
    """Same path as the clean-room fiscal block written from the paper."""
    need = 0.01 * RHO ** np.arange(50)
    paper = fiscal_2025.fiscal_paths('deficit_spending', 0.01, RHO, T=50)
    np.testing.assert_allclose(deficit.debt_path(need), paper['debt'], atol=1e-15)


@pytest.mark.parametrize('kwargs', [
    {'kind': 'tax_cut'}, {'kind': 'spending', 'financing': 'printing'},
    {'kind': 'spending', 'households': 'rich'}, {'kind': 'spending', 'size': 0},
    {'kind': 'spending', 'persistence': 1.0}, {'kind': 'spending', 'slope': 0},
    {'kind': 'spending', 'debt_persistence': 1.0}])
def test_bad_inputs_are_refused_before_solving(kwargs):
    if 'debt_persistence' in kwargs:
        with pytest.raises(ValueError):
            deficit.debt_path(np.ones(3), 1.0)
        return
    with pytest.raises(ValueError):
        deficit.shock(**kwargs)


def test_the_page_quotes_the_results_file():
    page = (ROOT / 'docs' / 'DEFICIT.md').read_text()
    printed = [[float(x) for x in row] for row in re.findall(
        r'^\| (?:published|rebate-calibrated) \| [\d.]+ \| (-?[\d.]+) \| (-?[\d.]+) \| (-?[\d.]+) \|$',
        page, re.M)]
    values = [r['multiplier']['year_1'] for r in RESULTS['rows']]
    assert len(printed) == 8
    np.testing.assert_allclose(np.array(printed).ravel(), values, atol=0.0051)


def test_what_the_page_says_about_the_table():
    rows = {(r['households'], r['slope'], r['kind'], r['financing']):
            r['multiplier'] for r in RESULTS['rows']}
    for households in deficit.HOUSEHOLDS:
        for financing in deficit.FINANCING:
            by_slope = [rows[households, s, 'spending', financing]['year_1']
                        for s in (0.1, 0.03, 0.01, 0.003)]
            assert by_slope == sorted(by_slope)
    transfers = [m for k, m in rows.items() if k[2] == 'transfer']
    assert len(transfers) == 8
    assert all(x < 0 for m in transfers for x in m.values())


@pytest.mark.slow
def test_tax_financing_is_the_published_model(ss, G_jac):
    ours = deficit.shock('spending', 0.01, RHO, financing='tax')
    published = model.shock('fiscal_spending', 0.01, RHO, ss=ss, G_jac=G_jac)
    for v in ('Y', 'C', 'I', 'pi', 'tax', 'i'):
        np.testing.assert_allclose(ours[v], published[v], atol=1e-8, err_msg=v)


@pytest.mark.slow
@pytest.mark.parametrize('kind', sorted(deficit.KINDS))
def test_debt_run_clears_markets_and_the_budget(kind):
    r = deficit.shock(kind, 0.01, RHO)
    # Not a target of the solve, so a leak anywhere would show here.
    assert np.abs(r['goods_mkt']).max() < 1e-6
    ss, jac = deficit.solve()
    d = {v: jac[v][deficit.KINDS[kind]] @ r['shock'] + jac[v]['Bg'] @ (r['debt'] / 100)
         for v in ('r', 'w', 'N', 'tax')}
    debt = r['debt'] / 100
    before = np.concatenate([[0.], debt[:-1]])
    revenue = (d['tax'] * ss['w'] * ss['N']
               + ss['tax'] * (d['w'] * ss['N'] + ss['w'] * d['N']))
    outlay = (r['shock'] + (1 + ss['r']) * before + d['r'] * ss['Bg'] - debt)
    np.testing.assert_allclose(revenue, outlay, atol=1e-9)


@pytest.mark.slow
def test_impact_does_not_depend_on_the_solution_horizon():
    long, short = (deficit.shock('transfer', 0.01, RHO, T=T)['multiplier']['impact']
                   for T in (300, 220))
    assert short == pytest.approx(long, rel=0.02)
