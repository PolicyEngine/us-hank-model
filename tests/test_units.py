"""Units of ``size`` and of the rate responses, derived from the model.

PolicyEngine/macro#211 found two wrappers describing ``size=-0.0025`` as "a
25bp easing" (it is 25bp a quarter, 100bp annualised) and ``size=0.01`` on
productivity as "1% TFP" (2.14% in the two-asset model). The conversions are
asserted here against the model's own equations and steady state, so a
description can be checked against a function rather than against prose.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from us_hank import model, one_asset

T = 300


# --- fast: arithmetic and the one-asset variant ------------------------------

def test_the_model_period_is_a_quarter():
    """rho_z = 0.966 and delta = 0.02 are quarterly values (ABRS Table B.III),
    and the steady-state rate 0.0125 is the paper's 5% a year over four."""
    assert model.PERIODS_PER_YEAR == 4
    cal = model.PRODUCTION_CALIBRATION
    assert cal['r'] * model.PERIODS_PER_YEAR == pytest.approx(0.05)
    assert cal['rstar'] == cal['r']


@pytest.mark.parametrize("size, bp", [(-0.0025, -100.0), (-0.000625, -25.0),
                                      (0.01, 400.0), (-0.0125, -500.0)])
def test_monetary_size_in_annualised_basis_points(size, bp):
    """-0.0025 is 100bp annualised, not 25bp; a 25bp move is -0.000625.

    The last case is the paper's Fig. 7a shock as this repo reads it: -5pp
    annualised is size=-0.0125 (tests/test_published_magnitude.py).
    """
    assert model.annualised_bp(size) == pytest.approx(bp)
    assert model.monetary_size(bp) == pytest.approx(size)


def test_unit_strings_quote_the_conversions_the_helpers_give():
    """The prose in SHOCK_UNITS must agree with the helper functions."""
    for units in (model.SHOCK_UNITS['monetary']['units'],
                  one_asset.SHOCK_UNITS['monetary']['units']):
        assert '-0.0025 = a 25bp-per-quarter cut' in ' '.join(units.split())
        assert 'about 100bp annualised' in units
        assert '-0.000625 = 25bp annualised' in units
    assert model.annualised_bp(-0.0025) == pytest.approx(-100)
    assert model.annualised_bp(-0.000625) == pytest.approx(-25)


def test_one_asset_units_are_reported():
    assert set(one_asset.SHOCK_UNITS) == set(one_asset.SHOCK_KINDS)
    for kind, inp in one_asset.SHOCK_KINDS.items():
        irf = one_asset.shock(kind, 0.01, 0.9, T=T)
        assert irf['units'] == one_asset.SHOCK_UNITS[kind]['units']
        assert one_asset.SHOCK_UNITS[kind]['input'] == inp == irf['shock_input']


def test_one_asset_tfp_level_is_a_percentage_but_two_asset_is_not():
    """Z_ss is 1 in the one-asset DAG, so there 0.01 IS a 1% TFP shock. The
    same size in the two-asset model is 2.14% (slow test below)."""
    ss = one_asset.solve_steady_state()
    assert ss['Z'] == pytest.approx(1.0)
    irf = one_asset.shock('productivity', 0.01, 0.9, T=T)
    assert irf['shock_pct_of_ss'][0] == pytest.approx(1.0)
    assert one_asset.SHOCK_UNITS['productivity']['level_equals_pct_of_ss']
    assert not model.SHOCK_UNITS['productivity']['level_equals_pct_of_ss']


def test_one_asset_steady_state_rate_differs_from_two_asset():
    """0.5% a quarter (2% a year) against 1.25% (5% a year): the same
    ``size`` is the same number of basis points in both, but a different
    share of the steady-state rate."""
    ss = one_asset.solve_steady_state()
    assert ss['rstar'] == pytest.approx(0.005)
    irf = one_asset.shock('monetary', -0.0025, 0.61, T=T)
    assert irf['shock_pct_of_ss'][0] == pytest.approx(-50.0)
    assert model.PRODUCTION_CALIBRATION['rstar'] == pytest.approx(0.0125)


def test_one_asset_rule_is_lagged_one_quarter():
    """1 + r_t = (1 + rstar_{t-1} + phi*pi_{t-1}) / (1 + pi_t): on impact the
    real return moves only with the inflation surprise, r_0 = -(1 + r)*pi_0,
    and the intercept itself arrives in quarter 1 (to first order,
    r_1 = rstar_0 + phi*pi_0 - (1 + r)*pi_1)."""
    ss = one_asset.solve_steady_state()
    size, rho = -0.0025, 0.61
    irf = one_asset.shock('monetary', size, rho, T=T)
    r, pi = irf['r'] / 100, irf['pi'] / 100
    assert r[0] == pytest.approx(-(1 + ss['r']) * pi[0], rel=1e-9)
    expected = size + ss['phi'] * pi[0] - (1 + ss['r']) * pi[1]
    assert r[1] == pytest.approx(expected, rel=1e-9)


def test_size_pct_of_ss_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown shock kind"):
        model.size_pct_of_ss('transfer', 0.01, ss={})


def test_one_asset_persistent_easing_also_raises_the_nominal_rate():
    """The same sign flip in the one-asset variant, at a lower persistence.
    Its rule is lagged, so the nominal rate set on impact is
    rstar_0 + phi*pi_0 (the identity pinned in
    test_one_asset_rule_is_lagged_one_quarter). For a -0.0025 intercept cut
    that is negative at persistence 0.5, crosses zero just below 0.6 and is
    +0.39pp at 0.9, while output rises throughout."""
    phi = one_asset.PRODUCTION_CALIBRATION['phi']

    def run(rho):
        irf = one_asset.shock('monetary', -0.0025, rho)
        return -0.25 + phi * irf['pi'][0], irf['Y'][0]

    (i_50, y_50), (i_55, _), (i_60, _), (i_90, y_90) = (
        run(rho) for rho in (0.5, 0.55, 0.6, 0.9))
    assert i_50 == pytest.approx(-0.053, abs=2e-3)
    assert i_55 < 0 < i_60
    assert i_90 == pytest.approx(0.386, abs=2e-3)
    assert y_50 > 0 and y_90 > 0
    assert 'rises after a cut' in ' '.join(
        one_asset.SHOCK_UNITS['monetary']['units'].split())


# --- slow: the two-asset model at production grids ---------------------------

@pytest.mark.slow
def test_size_pct_of_ss_matches_the_irf(ss, G_jac):
    for kind, size, rho in (('productivity', 0.01, 0.9),
                            ('fiscal_spending', 0.01, 0.8),
                            ('monetary', -0.0025, 0.61)):
        irf = model.shock(kind, size, rho, T=T, ss=ss, G_jac=G_jac)
        assert model.size_pct_of_ss(kind, size, ss=ss) == pytest.approx(
            irf['shock_pct_of_ss'][0])
    assert model.size_pct_of_ss('productivity', 0.01, ss=ss) == pytest.approx(
        2.138, abs=1e-3)
    assert model.size_pct_of_ss('fiscal_spending', 0.01, ss=ss) == pytest.approx(5.0)
    assert model.size_pct_of_ss('monetary', -0.0025, ss=ss) == pytest.approx(-20.0)


@pytest.mark.slow
def test_a_one_percent_tfp_shock_is_size_0_00468(ss, G_jac):
    size = model.size_from_pct_of_ss('productivity', 1.0, ss=ss)
    assert size == pytest.approx(0.004678, abs=1e-6)
    irf = model.shock('productivity', size, 0.9, T=T, ss=ss, G_jac=G_jac)
    assert irf['shock_pct_of_ss'][0] == pytest.approx(1.0)
    # First-order responses scale exactly, so the 0.01 response is 2.138
    # times the 1% response: quoting it as "a 1% TFP shock" overstates by that.
    big = model.shock('productivity', 0.01, 0.9, T=T, ss=ss, G_jac=G_jac)
    assert big['Y'][0] / irf['Y'][0] == pytest.approx(2.138, abs=1e-3)


@pytest.mark.slow
def test_monetary_size_is_the_intercept_of_the_quarterly_rule(ss, G_jac):
    """i_t - phi*pi_t = rstar_t in every quarter of the response.

    So ``size`` is a move in the intercept of a rule for the QUARTERLY nominal
    rate, and the nominal rate moves by ``size`` only if inflation does not
    respond. Derived from the general-equilibrium Jacobian, not from the
    units string.
    """
    size, rho = model.monetary_size(-100), 0.61
    assert size == pytest.approx(-0.0025)
    dx = size * rho ** np.arange(T)
    di = G_jac['i']['rstar'] @ dx
    dpi = G_jac['pi']['rstar'] @ dx
    assert np.allclose(di - ss['phi'] * dpi, dx, rtol=0, atol=1e-12)
    # The annualised intercept move is 100bp; the annualised policy rate
    # falls 53bp on impact (13bp a quarter, as SHOCK_UNITS says).
    assert model.annualised_bp(dx[0]) == pytest.approx(-100.0)
    assert model.annualised_bp(di[0]) == pytest.approx(-52.6, abs=1.0)
    assert 100 * di[0] == pytest.approx(-0.13, abs=5e-3)


@pytest.mark.slow
def test_rate_responses_are_quarterly(ss, G_jac):
    """``pi`` and ``r`` are quarterly rates in percentage points: the ex-post
    return identity r_0 = -(1 + r_ss)*pi_0 holds in those units, with the
    quarterly r_ss = 0.0125, and fails with an annualised one."""
    irf = model.shock('monetary', -0.0025, 0.61, T=T, ss=ss, G_jac=G_jac)
    assert ss['r'] == pytest.approx(0.0125)
    assert irf['r'][0] == pytest.approx(-(1 + ss['r']) * irf['pi'][0], rel=1e-9)
    assert irf['r'][0] != pytest.approx(-(1 + 4 * ss['r']) * irf['pi'][0], rel=1e-3)
    # Annualised: inflation +0.32pp, ex-post real return -0.32pp on impact.
    assert 4 * irf['pi'][0] == pytest.approx(0.316, abs=5e-3)


@pytest.mark.slow
def test_post_tax_labour_income_is_the_wage_bill_net_of_the_tax_path(ss, G_jac):
    """labour_income_post_tax is the first-order % change in (1 - tax)*w*N."""
    for kind, size, rho in (('fiscal_spending', 0.01, 0.8),
                            ('monetary', -0.0025, 0.61),
                            ('productivity', 0.01, 0.9)):
        irf = model.shock(kind, size, rho, T=T, ss=ss, G_jac=G_jac)
        dx = irf['shock']
        inp = irf['shock_input']
        level = (1 - ss['tax']) * ss['w'] * ss['N']
        d_level = (-(G_jac['tax'][inp] @ dx) * ss['w'] * ss['N']
                   + (1 - ss['tax']) * (G_jac['w'][inp] @ dx) * ss['N']
                   + (1 - ss['tax']) * ss['w'] * (G_jac['N'][inp] @ dx))
        assert np.allclose(irf['labour_income_post_tax'], 100 * d_level / level,
                           rtol=0, atol=1e-10)
        assert np.allclose(irf['i'], 100 * (G_jac['i'][inp] @ dx))


@pytest.mark.slow
def test_spending_rise_lowers_post_tax_labour_income(ss, G_jac):
    """G +1% of GDP, rho 0.8: the pre-tax wage bill rises 0.31% on impact and
    the wage bill households keep falls 0.48%, then 2.17% in quarter 1.

    The labour tax pays for the spending (docs/SHOCKS.md), so an incidence
    calculation that scales earnings by w and N alone and leaves the tax out
    has the wrong sign for workers for the first 28 quarters
    (PolicyEngine/macro#214).
    Regression pins on this implementation, not published values.
    """
    irf = model.shock('fiscal_spending', 0.01, 0.8, T=T, ss=ss, G_jac=G_jac)
    pre = irf['w'] + irf['N']
    post = irf['labour_income_post_tax']
    assert pre[0] == pytest.approx(0.313, abs=3e-3)
    assert post[0] == pytest.approx(-0.475, abs=5e-3)
    assert post[1] == pytest.approx(-2.166, abs=1e-2)
    # Opposite signs for the first 28 quarters: the pre-tax series turns
    # negative in quarter 28, the post-tax one positive in quarter 63.
    assert int(np.argmax(pre <= 0)) == 28 and (pre[:28] > 0).all()
    assert int(np.argmax(post >= 0)) == 63 and (post[:63] < 0).all()
    # Over 20 quarters: +2.1 percent-quarters before tax, -12.9 after.
    assert pre[:20].sum() == pytest.approx(2.13, abs=0.03)
    assert post[:20].sum() == pytest.approx(-12.94, abs=0.1)


@pytest.mark.slow
def test_monetary_easing_raises_post_tax_labour_income_by_more(ss, G_jac):
    """The reference easing lowers debt service, so the labour tax falls
    0.63pp on impact: +0.83% before tax is +1.81% after."""
    irf = model.shock('monetary', -0.0025, 0.61, T=T, ss=ss, G_jac=G_jac)
    assert irf['w'][0] + irf['N'][0] == pytest.approx(0.826, abs=5e-3)
    assert irf['labour_income_post_tax'][0] == pytest.approx(1.809, abs=1e-2)


# --- a persistent easing raises the policy rate (slow) ------------------------

@pytest.mark.slow
def test_persistent_easing_raises_the_policy_rate_on_impact(ss, G_jac):
    """size=-0.0025 is a cut in the rule's INTERCEPT. Whether the policy rate
    falls depends on the persistence, because i_0 = size + phi*pi_0 and a more
    persistent cut raises inflation more.

    At 0.61 the policy rate falls 0.13pp a quarter on impact. At 0.9, the
    default persistence in PolicyEngine Macro, it RISES 0.25pp a quarter
    (about +1pp annualised) and stays above steady state. This documents the
    behaviour; it is a property of the model with this rule, not a bug, and
    these are regression pins, not published values.
    """
    phi = float(ss['phi'])
    lo = model.shock('monetary', -0.0025, 0.61, T=T, ss=ss, G_jac=G_jac)
    hi = model.shock('monetary', -0.0025, 0.9, T=T, ss=ss, G_jac=G_jac)

    assert lo['i'][0] == pytest.approx(-0.132, abs=2e-3)
    assert hi['i'][0] == pytest.approx(0.253, abs=2e-3)
    assert model.annualised_bp(hi['i'][0] / 100) == pytest.approx(101.4, abs=1)
    # The rule, on impact: the cut is -0.25pp, inflation does the rest.
    for irf in (lo, hi):
        assert irf['i'][0] == pytest.approx(-0.25 + phi * irf['pi'][0],
                                            abs=1e-10)
    assert hi['pi'][0] == pytest.approx(0.336, abs=2e-3)
    # Above steady state for the first 100 quarters, peaking in quarter 1.
    assert (hi['i'][:100] > 0).all()
    assert int(np.argmax(hi['i'])) == 1


@pytest.mark.slow
def test_persistent_easing_is_still_an_easing(ss, G_jac):
    """At persistence 0.9 the policy rate rises, but the ex-ante real rate
    i_t - pi_{t+1} falls and output, consumption and investment rise. The
    sign of ``size`` gives the direction of the stance; the sign of ``i``
    does not."""
    hi = model.shock('monetary', -0.0025, 0.9, T=T, ss=ss, G_jac=G_jac)
    ex_ante = hi['i'][:-1] - hi['pi'][1:]
    assert ex_ante[0] == pytest.approx(-0.067, abs=2e-3)
    assert (ex_ante[:20] < 0).all()
    assert hi['r'][0] == pytest.approx(-0.340, abs=2e-3)
    assert hi['Y'][0] == pytest.approx(0.361, abs=2e-3)
    assert hi['C'][0] == pytest.approx(0.253, abs=2e-3)
    assert (hi['Y'][:20] > 0).all() and (hi['C'][:20] > 0).all()
    assert hi['I'][0] > 0


@pytest.mark.slow
def test_policy_rate_sign_flips_at_a_persistence_near_three_quarters(ss, G_jac):
    """The impact response of i to an intercept cut changes sign between
    persistence 0.75 and 0.76 (0.752 by root-finding on 26 Nov 2026)."""
    def i0(rho):
        return model.shock('monetary', -0.0025, rho, T=T, ss=ss,
                           G_jac=G_jac)['i'][0]
    assert i0(0.75) < 0 < i0(0.76)
    # Monotone in between the two documented cases.
    grid = [i0(rho) for rho in (0.61, 0.7, 0.75, 0.76, 0.8, 0.9)]
    assert all(a < b for a, b in zip(grid, grid[1:]))


@pytest.mark.slow
def test_an_easing_starts_to_raise_the_policy_rate_at_persistence_0_752(
        ss, G_jac):
    """Root of the impact response of i in the persistence. First-order, so
    it does not depend on the size of the cut. Output rises on both sides."""
    def i0(rho):
        return float(G_jac['i']['rstar'][0] @ rho ** np.arange(T))
    root = brentq(i0, model.REFERENCE_MONETARY_PERSISTENCE, 0.9)
    assert root == pytest.approx(0.7524, abs=5e-4)
    for rho, sign in ((root - 0.01, -1), (root + 0.01, 1)):
        irf = model.shock('monetary', -0.0025, rho, T=T, ss=ss, G_jac=G_jac)
        assert np.sign(irf['i'][0]) == sign
        assert irf['Y'][0] > 0


def test_reference_monetary_persistence_is_exported():
    import us_hank
    assert us_hank.REFERENCE_MONETARY_PERSISTENCE == 0.61
    assert model.REFERENCE_MONETARY_PERSISTENCE == 0.61


def test_the_units_string_warns_about_the_sign_of_the_policy_rate():
    units = ' '.join(model.SHOCK_UNITS['monetary']['units'].split())
    assert 'RAISES the policy rate' in units
    assert 'persistence above about 0.75' in units
