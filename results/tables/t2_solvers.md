### Assignments tried and run time (backtracking limit 20 s)

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

| instance     | method                  | assignments   | backtracks   | runtime (s)   | result     |
|:-------------|:------------------------|:--------------|:-------------|:--------------|:-----------|
| daily (33)   | BT + MRV + FC           | 33            | 0            | 0.64          | solved     |
| daily (33)   | BT + FC (no MRV)        | 33            | 0            | 0.07          | solved     |
| daily (33)   | BT plain                | 33            | 0            | 0.20          | solved     |
| daily (33)   | min-conflicts (3 seeds) | 33 ± 1        | -            | 0.03 ± 0.07   | solved 3/3 |
| stress (106) | BT + MRV + FC           | 106           | 0            | 3.50          | solved     |
| stress (106) | BT + FC (no MRV)        | 1298141       | 527356       | 20.00         | time_limit |
| stress (106) | BT plain                | 2478317       | 2478258      | 20.00         | time_limit |
| stress (106) | min-conflicts (3 seeds) | 7566 ± 19028  | -            | 1.69 ± 3.14   | solved 3/3 |
