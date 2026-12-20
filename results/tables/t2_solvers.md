### Assignments tried and run time (backtracking limit 60 s)

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

| instance     | method                  | assignments   | backtracks   | runtime (s)   | result     |
|:-------------|:------------------------|:--------------|:-------------|:--------------|:-----------|
| daily (33)   | BT + MRV + FC           | 33            | 0            | 0.57          | solved     |
| daily (33)   | BT + FC (no MRV)        | 33            | 0            | 0.07          | solved     |
| daily (33)   | BT plain                | 33            | 0            | 0.16          | solved     |
| daily (33)   | min-conflicts (5 seeds) | 33 ± 1        | -            | 0.03 ± 0.03   | solved 5/5 |
| stress (106) | BT + MRV + FC           | 106           | 0            | 3.17          | solved     |
| stress (106) | BT + FC (no MRV)        | 3538274       | 1543212      | 60.00         | time_limit |
| stress (106) | BT plain                | 6205059       | 6205000      | 60.00         | time_limit |
| stress (106) | min-conflicts (5 seeds) | 7506 ± 7058   | -            | 1.85 ± 1.50   | solved 5/5 |
