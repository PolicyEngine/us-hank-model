"""The opt-in full solution, against the toolkit's own solver and the linear
one. Values are regression pins on this implementation, not published ones."""

import json
from pathlib import Path

import numpy as np
import pytest

from us_hank import model, nonlinear


def test_bad_inputs_are_refused_before_any_solve():
    with pytest.raises(ValueError, match='unknown shock kind'):
        nonlinear.solve('transfers', np.zeros(5))
    with pytest.raises(ValueError, match='finite'):
        nonlinear.solve('monetary', [0.01, np.nan])
    with pytest.raises(ValueError, match='one-dimensional'):
        nonlinear.solve('monetary', np.zeros((2, 5)))


@pytest.fixture(scope='module')
def rise(ss):
    return nonlinear.shock_nonlinear('fiscal_spending', 0.01, 0.8, ss=ss)


@pytest.mark.slow
def test_it_agrees_with_the_toolkits_own_solver(ss, rise):
    """Same equations, different iteration: the whole path must agree."""
    _, dag = model.build_models()
    path = 0.01 * 0.8 ** np.arange(300)
    toolkit = dag.solve_impulse_nonlinear(
        ss, model.UNKNOWNS, model.TARGETS, {'G': path},
        outputs=['Y', 'C', 'I', 'tax'])
    for v in ('Y', 'C', 'I'):
        expected = 100 * np.asarray(toolkit[v]) / float(ss[v])
        assert np.max(np.abs(rise[v] - expected)) < 1e-4, v
    assert np.max(np.abs(rise['tax'] - 100 * toolkit['tax'])) < 1e-4


@pytest.mark.slow
def test_a_small_shock_gives_the_linear_answer(ss, G_jac):
    full = nonlinear.shock_nonlinear('monetary', 1e-5, 0.61, ss=ss)
    linear = model.shock('monetary', 1e-5, 0.61, ss=ss, G_jac=G_jac)
    assert set(linear) <= set(full)
    for v in ('Y', 'C', 'I', 'pi', 'r', 'tax', 'w', 'N', 'i',
              'labour_income_post_tax'):
        gap = np.max(np.abs(full[v] - linear[v])) / np.max(np.abs(linear[v]))
        assert gap < 0.025, v


@pytest.mark.slow
def test_it_prints_nothing(ss, capsys):
    nonlinear.shock_nonlinear('monetary', 1e-5, 0.61, ss=ss)
    assert capsys.readouterr().out == ''


@pytest.mark.slow
def test_the_goods_market_clears_although_it_is_not_targeted(rise):
    assert rise['goods_market_error'] < 2e-7


@pytest.mark.slow
@pytest.mark.parametrize('size,multiplier,five_years', [
    (-0.03, 0.0750, -0.0629), (-0.01, 0.1251, -0.0358),
    (0.01, 0.2508, 0.0160), (0.015, 0.3287, 0.0415),
    (0.0175, 0.4077, 0.0659)])
def test_the_multiplier_depends_on_size_and_sign(ss, size, multiplier,
                                                 five_years):
    """The linear model gives 0.175 at every size. 1.5% of GDP is beyond what
    the toolkit's own solver was shown to reach."""
    out = nonlinear.shock_nonlinear('fiscal_spending', size, 0.8, ss=ss)
    assert out['Y'][0] / (100 * size) == pytest.approx(multiplier, abs=2e-3)
    total = out['Y'][:20].sum() / (100 * out['shock'][:20].sum())
    assert total == pytest.approx(five_years, abs=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize('size,share,tax', [(0.01, 0.70, 0.301),
                                            (0.0175, 0.90, -0.112)])
def test_surprise_inflation_pays_for_most_of_the_first_quarter(ss, size, share,
                                                               tax):
    """The fall in real interest on public debt, as a share of the spending."""
    out = nonlinear.shock_nonlinear('fiscal_spending', size, 0.8, ss=ss)
    saved = -out['r'][0] / 100 * float(ss['Bg'])
    assert saved / size == pytest.approx(share, abs=0.01)
    assert out['tax'][0] == pytest.approx(tax, abs=5e-3)


@pytest.mark.slow
def test_a_shock_with_no_solution_raises(ss, monkeypatch):
    """An unconverged path must never be returned."""
    monkeypatch.setattr(nonlinear, 'MAX_ITERATIONS', 3)
    with pytest.raises(RuntimeError, match='no nonlinear solution'):
        nonlinear.shock_nonlinear('fiscal_spending', 0.01, 0.8, ss=ss)


def test_the_stored_limit_is_a_maximum_the_docs_quote():
    """The size must rise and then fall, or it shows no limit at all."""
    root = Path(__file__).resolve().parents[1]
    stored = json.loads((root / 'results/spending_limit.json').read_text())
    sizes = [p['size_pct_of_gdp'] for p in stored['points']]
    peak = sizes.index(max(sizes))
    assert 0 < peak < len(sizes) - 1
    assert sizes[:peak + 1] == sorted(sizes[:peak + 1])
    assert sizes[peak:] == sorted(sizes[peak:], reverse=True)
    assert stored['largest_size_pct_of_gdp'] == max(sizes)
    assert f'{max(sizes):.2f}% of GDP' in (root / 'docs/SHOCKS.md').read_text()
