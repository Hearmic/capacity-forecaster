# Backtest results

30 noise draws per scenario, threshold 85%, 10-month lead time.

| scenario   | policy     | on_time_rate   |   median_margin_days |   worst_margin_days |
|:-----------|:-----------|:---------------|---------------------:|--------------------:|
| warning    | forecaster | 100%           |                 27   |                  12 |
| warning    | linear_90d | 3%             |                -29   |                 -57 |
| warning    | static_70  | 0%             |               -106   |                -125 |
| crisis     | forecaster | 100%           |                 34.5 |                  17 |
| crisis     | linear_90d | 0%             |                -56   |                 -77 |
| crisis     | static_70  | 0%             |               -165.5 |                -178 |
| step       | forecaster | 100%           |                116   |                 112 |
| step       | linear_90d | 100%           |                122   |                 118 |
| step       | static_70  | 0%             |                -78.5 |                 -94 |
| noisy      | forecaster | 100%           |                 74.5 |                  13 |
| noisy      | linear_90d | 77%            |                 13.5 |                 -49 |
| noisy      | static_70  | 13%            |                -34   |                 -70 |
