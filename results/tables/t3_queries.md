### Exact inference (pgmpy VE) vs our rejection sampling, mean over 5 seeds

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

| query   | question                                            |   exact |   RS 1k |   |err| 1k |   kept 1k |   RS 100k |   |err| 100k |   kept 100k |
|:--------|:----------------------------------------------------|--------:|--------:|-----------:|----------:|----------:|-------------:|------------:|
| Q1      | P(Delay=yes | Weather=rain, RushHour=yes)           |   0.530 |   0.499 |      0.062 |    96.600 |     0.530 |        0.005 |    9814.000 |
| Q2      | P(Delay=yes | Roadworks=yes, PublicEvent=yes)       |   0.588 |   0.698 |      0.111 |    19.400 |     0.595 |        0.012 |    1683.600 |
| Q3      | P(Delay=yes | Weather=storm)                        |   0.612 |   0.623 |      0.044 |   109.200 |     0.612 |        0.003 |   10648.200 |
| Q4a     | P(Roadworks=yes | Congestion=high)                  |   0.372 |   0.379 |      0.029 |   173.400 |     0.374 |        0.003 |   17532.000 |
| Q4b     | P(Roadworks=yes | Congestion=high, PublicEvent=yes) |   0.213 |   0.238 |      0.034 |    66.600 |     0.213 |        0.001 |    6421.400 |
| Q5      | P(PublicEvent=yes | Delay=yes)                      |   0.191 |   0.199 |      0.024 |   301.200 |     0.189 |        0.002 |   29681.800 |
