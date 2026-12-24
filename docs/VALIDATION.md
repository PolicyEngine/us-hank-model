# Validation

[← README](../README.md)

**What is genuinely validated.** Six of the seven parameters the model
solves for internally reproduce ABRS (2021) Table B.III to the last published
digit. The seventh, φ, is 17% below the table as solved, and matches it after
multiplying by μw² (see "φ and the wage-markup convention" below):

| Parameter | Published | Solved here | Deviation |
|---|---|---|---|
| β discount factor | 0.976 | 0.9762739 | +2.7e-4 |
| χ1 portfolio adj. cost scale | 6.416 | 6.4164196 | +4.2e-4 |
| Z TFP | 0.468 | 0.4677898 | −2.1e-4 |
| α capital share | 0.33 | 0.3299492 | −5.1e-5 |
| μp price markup | 1.015 | 1.0152284 | +2.3e-4 |
| τ labour tax | 0.356 | 0.3560606 | +6.1e-5 |
| φ labour disutility (× μw²) | 2.073 | 2.0733059 | +3.1e-4 |

χ1 is the strongest check: it is solved numerically from a 6.5 starting guess
and lands on the published 6.416.

Market clearing: asset market 3.2e-13 (a solver target), goods market 3.3e-08
(**untargeted** — it holds only by Walras' law, so it is the honest measure of
steady-state accuracy and is five orders looser than the asset market).

**Goods market along a shock.** To first order the residual is below 1e-9 of
output for the shocks tested. On the nonlinear paths it is about 3e-8, the
steady state's own residual. Until 24 December 2026 it was up to 9e-5, because the toolkit's
market-clearing block charges the liquidity cost ω on this quarter's liquid
assets. The paper charges it on last quarter's (online appendix B.3, Market
Clearing), as the budget constraints require. `model.mkt_clearing` now does
the same. The equation is not a target, so no response changed.

**Grid refinement: the 1% target is missed.** `scripts/grid_refinement.py`
doubles the household grids, recalibrates β and χ1 to the same targets and
compares impact responses. CI recomputes it on every pull request.

| Change in the impact response | Output | Consumption | Investment |
|---|---|---|---|
| Monetary, −25bp a quarter, ρ 0.61 | +1.8% | +1.4% | +2.0% |
| Spending, +1% of GDP, ρ 0.8 | **−5.9%** (0.175 to 0.165) | +0.9% | +1.4% |
| Productivity, +0.01, ρ 0.9 | +1.0% | +1.1% | +0.9% |

The 70-point illiquid grid causes most of it (liquid grid alone: 2.7%):
doubling that alone changes the spending response by 5.7%. Doubling it again
takes the total to 7.7% (a multiplier of 0.162), so the change is shrinking but
had not stopped. The 5.9% is the effect of one doubling, not the distance from
a converged answer. As a rough extrapolation, the two illiquid-grid steps put
the converged multiplier about 9% below 0.175. The spending figure is
large partly because the response itself is small. The grid is the paper's, so
it was kept: a finer one would no longer reproduce Table B.III. That also
limits what the χ1 match shows. On the doubled grids the same targets need
χ1 = 6.658, not 6.416, and β = 0.977, not 0.976. The strict expected failure in
`tests/test_grid_refinement.py` will flag any change that meets the target.

The household block at full grids reproduces the upstream regression targets
(A, B, UCE) bit for bit; those are verbatim from `sequence-jacobian` v1.0.0's
`tests/base/test_two_asset.py`, and that test is *partial* equilibrium at the
solver's χ1=6.5 **guess**, so it validates the household code, not the
calibration.

**What is hit by construction and proves nothing.** Y=1, K=10, r=1.25%
quarterly, total wealth 14 (3.5× annual GDP), Bg=2.8 and G=0.2 are calibration
*inputs*. They are imposed, and (Z, α, μp, τ, φ) are backed out to make them
consistent. Do not read them as a successful replication. Four of the seven
parameters in the table above are also closed-form in these inputs
(`partial_ss` and `fiscal`): mc = 1 − r(p − K)/Y = 0.985 with p = 14 − 2.8,
so μp = 1/mc = 1.015228, α = (r + δ)K/(Y·mc) = 0.329949, Z = Y·K^(−α) =
0.46779, w = mc(1 − α)Y = 0.66 and τ = (r·Bg + G)/(w·N) = 0.356061. They
match whenever the inputs do. β and χ1 test the household solve, and so does
φ, whose closed form uses UCE, an output of the household block.

**φ and the wage-markup convention.** This DAG's `union_ss` block solves
φ = (1 − τ)·w·UCE / (μw·N^(1+ν)) = 1.7134759, where UCE = ∫ e·c^(−σ). That is
the steady state of the wage Phillips curve as the published Econometrica
online appendix writes it (Appendix B.3, Unions), with the after-tax wage term
divided by μw, so the wage is μw times the marginal rate of substitution. The
NBER working-paper version (w26123, eq. 69) writes the same curve with μw
multiplying that term instead. Its steady state is φ = μw·(1 − τ)·w·UCE/N^(1+ν)
= 2.0733059 here, which is exactly μw² = 1.21 times ours. Both versions print
φ = 2.073 in the calibration table. So Table B.III's φ follows the working
paper's convention, and this implementation follows the published equation,
which is also the one that puts the wage above the MRS. The two φ values
describe the same steady state (same β, χ1, prices and allocations). In
dynamics, the multiplying form scales the union's wage-gap term by μw² for a
given κw, so IRFs from code written in that convention would not be
comparable one for one. One case is measured: impact consumption after the
paper's monetary shock is 1.468% under the multiplying form against 1.485%
here (see the next paragraph); nothing else is. The test suite asserts
vphi·μw² against 2.073 and states the convention.

**IRF signs are checked; one stated magnitude is compared, with unsettled units.**
Monetary easing is expansionary, tax-financed G crowds out C and I under an
active Taylor rule, and TFP shocks are expansionary and disinflationary — all
gated by tests. ABRS (2021) plots no Y/C/I/π impulse responses for the
two-asset model, but its text states one magnitude: the impact consumption
response to a −5pp Taylor-rule shock with quarterly persistence 0.6 is 1.46%
on the linear solution and 1.36% on the nonlinear one. These numbers are from
the working paper's text (NBER w26123, pp. 40–41, Fig. 8a); the figure is
Fig. 7a in the Econometrica version, which prints different numbers (next
paragraph). This model
gives 1.485% (+1.7%) and 1.388% (+2.1%), and the nonlinear/linear ratio is
0.935 against 0.932. The paper does not state the shock's units; annualised
percentage points is inferred, since the quarterly reading gives 5.94%. Part
of the linear gap is the wage-markup convention above (1.468% under the
paper-era form). `tests/test_published_magnitude.py` gates these to 3%.

**The published paper prints different numbers, and its units are not
settled.** The Econometrica text (pp. 2404–2405, opened 24 December 2026) says
0.86% linear and 0.81% nonlinear for this exercise, not 1.46% and 1.36%. There
are two readings of "% deviation from ss", the label on the axis of Fig. 7a:

| Reading | Model, linear / nonlinear | Against 0.86 / 0.81 (Econometrica) | Against 1.46 / 1.36 (w26123, not rechecked) |
|---|---|---|---|
| Consumption reading: % of steady-state consumption (the literal one) | 1.485 / 1.388 | 73% / 71% too high | 1.7% / 2.1% too high |
| Output reading: % of steady-state output (100 × level change, output = 1) | 0.864 / 0.808 | rounds to both | 41% too low (both) |

The two model figures differ only by C/Y = 0.582 in the steady state. So the
model fits each version of the paper on one reading, and a different reading
each time. What the sources say:

- The article and its online appendix do not define the response's unit beyond
  the axis label, and do not say whether −5pp is annualised.
- The authors' public one-asset notebook plots `100 * C`, undivided, under the
  same label. Consumption equals output there, so this does not decide it.
- The replication archive named in the article
  (`github.com/shade-econ/ssj-replication`) returned "not found" on 24
  December 2026. The publisher's copy is a data-and-programs zip that was not
  downloaded. Its Figure 7 code would settle the question.
- The working paper could not be opened that day (the site refused automated
  access), so its 1.46% and 1.36% were not rechecked.

**What the two versions suggest.** The working paper prints 1.46% and 1.36%, as
quoted in this repository since November 2026 and not reopened. Econometrica
prints 0.86% and 0.81%. The ratios are 0.589 and 0.596, about 1% and 2% above
the model's C/Y of 0.582. A change of unit between versions, from % of
consumption to % of output, would give roughly that. This is an inference:
neither version states its unit. On the matching reading the model is near
both: 1.485 / 1.388 against the working paper, 0.864 / 0.808 against
Econometrica. Under the working paper's wage-markup convention the model's
linear figure is 1.468, and 0.864 / 1.468 = 0.589, the same as the ratio of the
two printed linear numbers.

Each reading was chosen because it matches, so neither match is independent
evidence and this is not an established replication.

No other variable, horizon or shock is compared with a published magnitude:
output, investment, inflation and the fiscal and productivity responses are
sign-checked only, and the impact peaks here have no hump. The
`-25bp, ρ=0.61` convention used in the examples comes from the upstream
repo's notebook and its *one-asset* test, not from the paper.

Responses are exactly linear in shock size (machine precision) — that is a
property of the sequence-space method, not evidence about the economy. The
model itself is not linear at the sizes quoted in the README; see "The spending
numbers are first-order" in [SHOCKS.md](SHOCKS.md).

## Every claim, its number, and what backs it

| Claim | Number | Test | Status |
|---|---|---|---|
| β, χ1 match Table B.III | 0.9762739, 6.4164196 | `test_steady_state.py::test_internally_calibrated_parameters_match_published_table` | matches a published value |
| φ × μw² matches Table B.III | 2.0733059 | `test_steady_state.py::test_vphi_matches_published_table_in_the_working_paper_convention` | matches a published value (after the convention conversion) |
| Impact consumption, Fig. 7a shock, % of steady-state output | 0.864 / 0.808 vs 0.86 / 0.81 (Econometrica) | `test_published_magnitude.py` | matches only on a reading inferred from the match |
| Same responses, % of steady-state consumption | 1.485 / 1.388 vs 1.46 / 1.36 (w26123) | `test_published_magnitude.py` | within about 2%; working-paper value not rechecked on 24 December 2026 |
| Z, α, μp, τ match Table B.III | 0.4677898, 0.3299492, 1.0152284, 0.3560606 | `test_steady_state.py` | closed-form in inputs |
| Impact responses move less than 1% when grids double | **not met**: 5.9% | `test_grid_refinement.py`, `results/grid_refinement.json` | known miss, reported |
| Goods market clears along a shock (untargeted) | below 1e-9 to first order (gated at 1e-8); about 3e-8 nonlinear (gated at 2e-7) | `test_scenarios.py::test_equilibrium_conditions_hold_along_every_shock` | identity or property test |
| Goods market clears in the steady state (untargeted) | 3.3e-08 (gated below 1e-7) | `test_steady_state.py::test_market_clearing_residual_magnitudes` | identity or property test |
| G is labour-tax financed period by period | 1e-12 | `test_shocks.py::test_fiscal_spending_is_tax_financed_not_deficit_financed` | identity or property test |
| Linearity, r₀ = −(1 + r)π₀, household budget, ss fixed point | — | `test_shocks.py` (linearity), `test_scenarios.py`, `test_spending_mechanism.py` | identity or property test |
| Monetary reference shock: Y / C / I / π / i on impact | 0.493 / 0.300 / 1.698 / 0.079 / −0.132 | `test_scenarios.py::test_monetary_reference_shock_is_pinned` | regression pin, no external benchmark |
| Spending multipliers (ρ 0.8 / 0.9), nonlinear 0.251 | 0.175 / 0.075 | `test_scenarios.py` | regression pin, no external benchmark |
| `size` is the intercept of the quarterly rule; `pi`, `r` are quarterly rates; `labour_income_post_tax` is the % change in (1 − tax)·w·N | 1e-12; 1e-9; 1e-10 | `test_units.py` | identity or property test |
| Post-tax against pre-tax wage bill: G +1% of GDP (ρ 0.8) on impact; reference easing on impact | −0.48% against +0.31% (opposite signs for 28 quarters); +1.81% against +0.83% | `test_units.py` | regression pin, no external benchmark |
| MPCs, hand-to-mouth, high-MPC share | 0.058; 0.104 / 0.091 / 0.083; 0.537; 3.1% at $1,000 | `test_distributional.py`, `test_refined_mpc.py` | regression pin, no external benchmark |
| β-het table rows (both tables in [BETA_HET.md](BETA_HET.md)) | see [BETA_HET.md](BETA_HET.md) | `test_beta_het.py` | regression pin, no external benchmark |
| β-het sensitivity; median-mode bracket; Bh = 0.5 recalibration; 2%-of-GDP non-convergence | — | none | measured once, not gated |
