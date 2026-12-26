# Debt-financed spending and transfers

[← README](../README.md)

In the published model government debt is fixed, so the labour tax pays for a
spending rise in the same quarter. `us_hank.deficit` lets debt move and adds a
transfer paid equally to every household. It is opt-in and changes no other
result.

```python
from us_hank import deficit
r = deficit.shock('spending', 0.01, 0.8, financing='debt')
r['multiplier']   # impact, year_1, five_years
```

Debt rises by the full cost of the policy and is then paid back at 2.5% of the
extra stock a quarter (Auclert, Rognlie and Straub 2025, Table 1). The labour
tax closes the budget every quarter.

## What it shows

**The spending multiplier depends on how steep the price and wage curves are,
much more than on who pays.** First-year multipliers, a shock with persistence
0.8, output per unit of spending or transfers:

| Households | Curve slope | Spending, tax-financed | Spending, debt-financed | Transfer, debt-financed |
|---|--:|--:|--:|--:|
| published | 0.1 | 0.08 | 0.36 | -1.50 |
| published | 0.03 | 0.51 | 0.60 | -1.06 |
| published | 0.01 | 0.87 | 0.83 | -0.65 |
| published | 0.003 | 1.08 | 1.05 | -0.27 |
| rebate-calibrated | 0.1 | 0.32 | 0.21 | -2.71 |
| rebate-calibrated | 0.03 | 0.51 | 0.42 | -1.99 |
| rebate-calibrated | 0.01 | 0.76 | 0.76 | -1.13 |
| rebate-calibrated | 0.003 | 1.03 | 1.24 | -0.13 |

A steep curve turns extra demand into inflation, the Taylor rule raises the
real rate, and investment and consumption fall. The paper's slope is 0.1 for
both curves. Ramey (2019) puts the multiplier on government purchases at 0.6 to
1. This table does not say which slope is right: no slope here was estimated
or chosen to fit, and the published value stays the default.

**The transfer multiplier is negative in every row.** Two things cause it:

- the labour tax that later repays the debt raises wage claims at once, which
  raises inflation and the real rate;
- households must hold the extra debt, which also raises the real rate and
  lowers investment.

Evidence for the US is of positive multipliers on transfers. **Do not use this
model to score a transfer.** Households that spend more of a rebate do not
repair this: with the rebate-calibrated households consumption reacts more, and
so do inflation and the real rate.

## Limits

- First-order responses, as in `us_hank.model.shock`.
- The repayment rule and the shock persistence are assumptions.
- "Rebate-calibrated" households are the `beta_het` variant, set to a quarterly
  spending response of 0.20 to a $1,000 rebate.
- The impact figure for tax-financed spending at slope 0.1 (0.175) is
  the published model's own.

`scripts/deficit_multipliers.py` writes `results/deficit_multipliers.json`, and
CI checks that it is current. `tests/test_deficit.py` ties the table to it.
