# DAG assumptions

## Edges

| Cause | Effect | Why |
|---|---|---|
| `treated_post` | `revenue` | Dynamic pricing change moves revenue (the effect we want) |
| `competitor_price` | `treated_post` | Pricing change was launched in response to competitor pricing |
| `competitor_price` | `revenue` | Competitor price shifts demand toward/away from us |
| `log_population` | `marketing_spend` | Bigger markets get bigger marketing budgets |
| `log_population` | `revenue` | Market size drives baseline demand |
| `log_population` | `treated_post` | Treated market was chosen partly on size |
| `avg_income` | `revenue` | Income level shifts spend per order |
| `avg_income` | `competitor_price` | Competitors price to local income |
| `marketing_spend` | `revenue` | Marketing drives demand |
| `is_weekend` | `revenue` | Weekly seasonality |
| `is_weekend` | `marketing_spend` | Spend is scheduled around weekly demand |
| `is_weekend` | `competitor_price` | Competitors run weekend promos |
| `day_index` | `treated_post` | Treatment switches on at a calendar date |
| `day_index` | `revenue` | Trend / long-run seasonality |
| `day_index` | `competitor_price` | Competitor price drifts over time |

## Key assumptions

1. SUTVA is violated by design: same-region neighbours (is_neighbor=1) receive spillover, so they are excluded from the donor pool.
2. No unmeasured confounders affect both pricing launch and revenue beyond the nodes shown.
3. Parallel-trends-style assumption: donor markets share the treated market's pre-period dynamics (tested in Week 2 via MSPE).
4. No anticipation: revenue did not change before the launch date.
