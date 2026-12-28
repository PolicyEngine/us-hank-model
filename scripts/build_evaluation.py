"""Write results/evaluation.json: every us-hank check in the evaluation contract.

    python scripts/build_evaluation.py           # solve the model, write the file
    python scripts/build_evaluation.py --check   # solve again, fail if it differs

The contract (check ids, roles and pass rules) lives in PolicyEngine/macro,
evaluation/registry.json. This file supplies values and benchmarks only; it
does not work out verdicts. Every value is computed here from the packaged
model at production grids (about two minutes), or read from
results/grid_refinement.json. None is typed in.

``--check`` compares computed values with a relative tolerance of 1e-5,
because the last digits differ between platforms, and everything else exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from us_hank import beta_het, distributional, model

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'evaluation.json'
GRID_RESULTS = ROOT / 'results' / 'grid_refinement.json'
REL_TOL = 1e-5
T = 300
OPENED = '2026-12-24'

# The paper's Figure 7a shock: -5 annualised percentage points, quarterly
# persistence 0.6, as a level change in the quarterly rule's intercept.
PAPER_SHOCK = (model.monetary_size(-500), 0.6)
MONETARY_REFERENCE = (-0.0025, model.REFERENCE_MONETARY_PERSISTENCE)
SPENDING_REFERENCE = (0.01, 0.8)     # 1% of quarterly GDP
REBATE_DOLLARS = 500                 # per household

STEADY_STATE_TARGETS = {'Y': 1.0, 'K': 10.0, 'r': 0.0125, 'B': 1.04,
                        'Bg': 2.8, 'G': 0.2}
TOTAL_WEALTH = 14.0

# Benchmark numbers, sources and locators are fixed in the registry; these
# copies must equal it (tests/test_evaluation.py).
ABRS = 'Auclert, Bardoczy, Rognlie and Straub (2021), Econometrica'
ABRS_APPENDIX_URL = (
    'https://econometricsociety.org/publications/econometrica/2021/09/01/'
    'using-sequence-space-jacobian-solve-and-estimate-heterogeneous/supp/'
    'ecta200326-sup-0001-onlineappendix.pdf')
ABRS_CODE = ('Auclert, Bardoczy, Rognlie and Straub (2021), Econometrica, '
             'replication files')
ABRS_CODE_URL = (
    'https://www.econometricsociety.org/publications/econometrica/2021/09/01/'
    'using-sequence-space-jacobian-solve-and-estimate-heterogeneous/supp/'
    '17434_Data_and_Programs.zip')


def _nonlinear(ss, instrument, path):
    """Impact responses on the model's own nonlinear transition."""
    _, dag = model.build_models()
    nl = dag.solve_impulse_nonlinear(ss, model.UNKNOWNS, model.TARGETS,
                                     {instrument: path})
    worst = max(np.max(np.abs(nl[k])) for k in model.TARGETS)
    if worst > 1e-7:
        raise RuntimeError(f'nonlinear transition did not converge: {worst}')
    return nl


def compute() -> dict:
    """Solve the model and return every number the file reports."""
    ss = model.solve_steady_state()
    G = model.solve_jacobian(ss, T=T)

    size, rho = PAPER_SHOCK
    drstar = size * rho ** np.arange(T)
    dC = float((G['C']['rstar'] @ drstar)[0])

    size, rho = MONETARY_REFERENCE
    dr = size * rho ** np.arange(T)
    y_mon = float((G['Y']['rstar'] @ dr)[0])
    y_mon_nl = float(_nonlinear(ss, 'rstar', dr)['Y'][0])

    size, rho = SPENDING_REFERENCE
    dg = size * rho ** np.arange(T)
    y_g_path = G['Y']['G'] @ dg
    y_g = float(y_g_path[0])
    pv = (1 + float(ss['r'])) ** -np.arange(20.0)
    y_g_nl = float(_nonlinear(ss, 'G', dg)['Y'][0])

    windfall = (REBATE_DOLLARS / beta_het.Q_GDP_PER_HOUSEHOLD
                / distributional.mean_quarterly_labour_income(ss))

    misses = [abs(float(ss[k]) / v - 1)
              for k, v in STEADY_STATE_TARGETS.items()]
    misses.append(abs(float(ss['A'] + ss['B']) / TOTAL_WEALTH - 1))

    return {
        'beta': float(ss['beta']),
        'chi1': float(ss['chi1']),
        'vphi': float(ss['vphi']),
        'vphi_working_paper': float(ss['vphi'] * ss['muw'] ** 2),
        'muw_squared': float(ss['muw'] ** 2),
        'c0_pct_of_output': 100 * dC / float(ss['Y']),
        'c0_pct_of_consumption': 100 * dC / float(ss['C']),
        'multiplier_impact': y_g / size,
        # Undiscounted: total output over total spending, quarters 0-19.
        'multiplier_20q': float(y_g_path[:20].sum() / dg[:20].sum()),
        # Present value: both sums discounted at the steady-state real rate.
        'multiplier_20q_pv': float((pv * y_g_path[:20]).sum()
                                   / (pv * dg[:20]).sum()),
        'multiplier_impact_nonlinear': y_g_nl / size,
        'mpc_500': distributional.refined_aggregate_mpc(ss, windfall),
        'gap_monetary': abs(y_mon - y_mon_nl) / abs(y_mon_nl),
        'gap_spending': abs(y_g - y_g_nl) / abs(y_g_nl),
        # Below solver tolerance the exact figure is noise, so report a bound.
        'steady_state_miss': max(max(misses), 1e-10),
    }


def _benchmark(kind, source=None, locator=None, url=None, quote=None,
               value=None, low=None, high=None, printed=None,
               opened=None):
    out = {'kind': kind, 'value': value, 'low': low, 'high': high,
           'source': source, 'locator': locator, 'url': url, 'quote': quote,
           'opened': (opened or OPENED) if source else None, 'approx': False}
    if printed is not None:
        out['printed'] = printed
    return out


def _none():
    return _benchmark('none')


def _check(id_, role, value, unit, benchmark, test, note,
           path='scripts/build_evaluation.py'):
    return {'id': id_, 'role': role,
            'value': None if value is None else float(f'{value:.8g}'),
            'unit': unit, 'interval': None, 'benchmark': benchmark,
            'evidence': {'path': path, 'test': test},
            'note': ' '.join(note.split())}


def build(v: dict) -> dict:
    """The evaluation document for computed values ``v``. The grid row comes
    from results/grid_refinement.json, which its own CI job recomputes."""
    grid = json.loads(GRID_RESULTS.read_text())
    moved = grid['cases']['all_doubled']['relative_change']
    mon = max(abs(x) for x in moved['monetary'].values())
    tfp = max(abs(x) for x in moved['productivity'].values())
    illiquid = grid['cases']['illiquid_doubled']['largest_change']
    liquid = grid['cases']['liquid_doubled']['largest_change']
    # Geometric extrapolation of the spending multiplier in the illiquid grid.
    y0, y1, y2 = (grid['cases'][c]['impact_pct']['fiscal_spending']['Y']
                  for c in ('production', 'illiquid_doubled',
                            'illiquid_quadrupled'))
    ratio = (y2 - y1) / (y1 - y0)
    far = 100 * (1 - (y2 + (y2 - y1) * ratio / (1 - ratio)) / y0)
    checks = [
        _check(
            'beta_calibrated', 'held_out', v['beta'],
            'quarterly discount factor',
            _benchmark('point', ABRS,
                       'Table B.III, appendix p. 10', ABRS_APPENDIX_URL,
                       'Discount factor 0.976', value=0.976, printed='0.976'),
            'tests/test_steady_state.py::test_internally_calibrated_'
            'parameters_match_published_table',
            '''Solved numerically so that the asset market clears at a 1.25%
            quarterly real rate, which is an input. The solver starts at the
            published value, 0.976. It tests the household block; it says
            nothing about whether the model fits US data.'''),
        _check(
            'chi1_calibrated', 'held_out', v['chi1'],
            'portfolio adjustment cost scale, model units',
            _benchmark('point', ABRS,
                       'Table B.III, appendix p. 10', ABRS_APPENDIX_URL,
                       'Portfolio adj. cost scale 6.416', value=6.416, printed='6.416'),
            'tests/test_steady_state.py::test_internally_calibrated_'
            'parameters_match_published_table',
            f'''Solved numerically so that liquid assets equal 1.04 of quarterly
            output. The solver starts at 6.5, not at the published value. The match holds on the
            paper's grid only: with the grids doubled the same targets need
            {grid['cases']['all_doubled']['chi1']:.3f}. A replication check,
            not evidence about US portfolios.'''),
        _check(
            'vphi_calibrated', 'held_out', v['vphi'],
            'disutility of labour scale, model units',
            _benchmark('point', ABRS_CODE,
                       'figures_tables.ipynb, printed output for Table B.3',
                       ABRS_CODE_URL, 'vphi = 1.713 ( N= 1 )', value=1.713,
                       printed='1.713', opened='2026-12-28'),
            'tests/test_steady_state.py::test_vphi_matches_the_authors_own_'
            'printed_output',
            f'''The benchmark is what the authors' own code prints. The paper's
            Table B.III says 2.073 instead. That is this value times the wage
            markup squared, {v['muw_squared']:.2f}: {v['vphi_working_paper']:.4f},
            the definition in the 2019 working paper (NBER w26123, eq. 69). The
            paper's wage equation (B.3) and the authors' code both use the
            definition used here. Until 28 December 2026 the benchmark was
            2.073 and the row had no verdict. It was changed with this model's
            value known, after the authors' file was opened.'''),
        _check(
            'impact_consumption_paper', 'held_out', v['c0_pct_of_output'],
            'change in consumption on impact, % of steady-state output, '
            'linear solution',
            _benchmark('point', ABRS, 'Figure 7(a) and text, pp. 2404-2405',
                       'https://par.nsf.gov/servlets/purl/10310133',
                       '0.81% on impact, rather than 0.86%', value=0.86),
            'tests/test_published_magnitude.py::test_econometrica_'
            'impact_consumption_in_percent_of_output',
            f'''Shock: -5pp annualised to the Taylor rule (-1.25pp a quarter),
            quarterly persistence 0.6. The figure's axis says only "% deviation
            from ss". The authors' own replication code (the publisher's data
            and programs file, opened 28 December 2026) settles the units: it
            shocks the quarterly rate by -0.0125 and plots 100 times the change
            in the level of consumption, with steady-state output equal to 1.
            So the figure is a % of output, and the model gives
            {v['c0_pct_of_output']:.3f} against 0.86. As a % of consumption the
            same response is {v['c0_pct_of_consumption']:.3f}. We had already
            seen that the output reading matches before opening the code.
            One variable, one shock, on impact only: it shows the paper is
            reproduced, not that the size is right for the US.'''),
        _check(
            'spending_multiplier_impact', 'held_out', v['multiplier_impact'],
            'change in output per unit of spending on impact, linear solution',
            _benchmark('range',
                       'Ramey (2019), Journal of Economic Perspectives 33(2)',
                       'Abstract, p. 89',
                       'https://www.aeaweb.org/articles?id=10.1257/'
                       'jep.33.2.89',
                       'a fairly narrow range, 0.6 to 1 for spending '
                       'multipliers', low=0.6, high=1.0),
            'tests/test_scenarios.py::test_spending_tax_path_and_multiplier_'
            'are_pinned',
            f'''Spending up 1% of quarterly GDP, persistence 0.8, paid for in
            full each quarter by a tax on labour. NOT LIKE FOR LIKE: Ramey's
            estimates are mostly cumulative over 0 to 20 quarters and mix ways
            of paying. Her Table 1 mixes present-value and undiscounted
            cumulative multipliers. The model's 20-quarter cumulative multiplier is
            {v['multiplier_20q']:.4f} undiscounted and
            {v['multiplier_20q_pv']:.4f} discounted at the 1.25% quarterly
            steady-state real rate; the nonlinear impact multiplier is
            {v['multiplier_impact_nonlinear']:.3f}. All are below the range.
            Main reason, checked by a counterfactual: the labour tax raises the
            wage unions set, inflation rises and the Taylor rule raises the
            real rate from the next quarter. With the tax kept out of wage setting the impact
            multiplier is 0.68 (tests/test_spending_mechanism.py).'''),
        _check(
            'mpc_500_quarterly', 'held_out', v['mpc_500'],
            'share of a $500 per household windfall consumed in the quarter',
            _benchmark('range',
                       'Earlier rebate studies as summarised in Borusyak, '
                       'Jaravel and Spiess (2024)',
                       'arXiv:2108.12419, pp. 5 and 32',
                       'https://arxiv.org/pdf/2108.12419',
                       'quarterly MPX for nondurable expenditure range from '
                       '15-25%', low=0.15, high=0.25),
            'tests/test_refined_mpc.py::test_refined_rebate_mpcs_are_pinned_'
            'and_still_below_the_literature',
            '''Unexpected liquid windfall at steady-state prices, on a refined
            liquid grid. Dollars are scaled by US GDP of $31tn and 133m
            households. The range is the one this repository already used. The
            same paper's own estimates are lower: 8-11% for nondurables in the
            text (p. 5), printed as 6.9-10.2% in Table 3 (p. 33), and a
            model-consistent MPC of 7.8-11.4% (Table 3), which would
            contain this value. The evidence is disputed.
            Reason for the low value: half of households are at the liquid
            borrowing limit, but most hold illiquid wealth and put most of a
            rebate there, because small portfolio changes cost almost nothing.
            That split comes from a test with a $1,000 rebate, not $500
            (tests/test_refined_mpc.py). Not recalibrated.'''),
        _check(
            'grid_refinement_max_change', 'internal_check',
            grid['largest_change'],
            'largest relative change in the impact responses of output, '
            'consumption and investment, three reference shocks',
            _none(),
            'tests/test_grid_refinement.py::test_impact_responses_move_by_'
            'less_than_one_percent',
            f'''MISSES THE 1% TARGET. The largest change is output after a
            spending rise, where the response itself is small. Largest change
            after a monetary shock: {mon:.3f}; after a productivity shock:
            {tfp:.3f}. The illiquid-asset grid causes most of it: doubling
            that alone gives {illiquid:.3f} (liquid grid alone: {liquid:.3f}).
            This is the effect of one doubling, not the distance from a
            converged answer. As a rough extrapolation, the two illiquid-grid
            steps put the converged multiplier about {far:.0f}% below
            {v['multiplier_impact']:.3f}. The grid is the one in the paper, so
            it was not changed. The steady state is recalibrated to the same targets
            on each grid. The three income states are kept.''',
            path='results/grid_refinement.json'),
        _check(
            'linear_vs_nonlinear_output', 'internal_check',
            max(v['gap_monetary'], v['gap_spending']),
            'gap between linear and nonlinear impact output, share of the '
            'nonlinear response, larger of two reference shocks',
            _none(),
            'tests/test_scenarios.py::test_spending_multiplier_is_strongly_'
            'nonlinear_at_1pct_of_gdp',
            f'''Spending up 1% of GDP (persistence 0.8):
            {v['gap_spending']:.3f}. Monetary easing of 25bp a quarter
            (persistence 0.61): {v['gap_monetary']:.3f}. model.shock is
            linear, so it gives a spending multiplier of
            {v['multiplier_impact']:.3f} where the nonlinear model gives
            {v['multiplier_impact_nonlinear']:.3f}. In one earlier run at 2% of GDP the nonlinear
            solve did not converge (docs/SHOCKS.md).'''),
        _check(
            'steady_state_targets', 'calibration_target',
            v['steady_state_miss'],
            'largest relative miss across the targets (floor 1e-10)',
            _none(),
            'tests/test_steady_state.py::test_wealth_targets',
            '''Quarterly output 1, capital 10, real rate 1.25% a quarter, total
            wealth 14, government bonds 2.8, spending 0.2 and liquid assets
            1.04. All are inputs, so hitting them proves nothing.'''),
    ]
    return {
        'schema': 1,
        'model_id': 'us-hank',
        'generator': 'scripts/build_evaluation.py',
        'data_vintage': 'none: calibrated model with no data vintage '
                        '(sequence-jacobian 1.0.0, production grids)',
        'checks': checks,
    }


def differences(want, got, path='') -> list[str]:
    """Where two documents differ. Numbers in ``value`` may differ by REL_TOL;
    everything else, including the figures quoted in notes, must be equal."""
    if isinstance(want, dict) and isinstance(got, dict):
        out = [f'{path}/{k}: missing on one side'
               for k in sorted(set(want) ^ set(got))]
        for k in want.keys() & got.keys():
            out += differences(want[k], got[k], f'{path}/{k}')
        return sorted(out)
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [f'{path}: {len(want)} items against {len(got)}']
        return [d for i, (a, b) in enumerate(zip(want, got))
                for d in differences(a, b, f'{path}[{i}]')]
    if (path.endswith('/value') and isinstance(want, float)
            and isinstance(got, float)
            and math.isclose(want, got, rel_tol=REL_TOL)):
        return []
    return [] if want == got else [f'{path}: {want!r} against {got!r}']


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='fail if the committed file differs')
    args = parser.parse_args(argv)
    doc = build(compute())
    if args.check:
        found = differences(json.loads(OUTPUT.read_text()), doc)
        for d in found:
            print(d, file=sys.stderr)
        print('evaluation.json is stale' if found
              else 'evaluation.json is up to date')
        return 1 if found else 0
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {OUTPUT}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
