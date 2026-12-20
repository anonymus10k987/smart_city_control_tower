### Exact inference (pgmpy VE) vs our rejection sampling, mean over 20 seeds

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

| query   | question                                            |   exact |   RS 1k |   |err| 1k |   kept 1k |   RS 100k |   |err| 100k |   kept 100k |
|:--------|:----------------------------------------------------|--------:|--------:|-----------:|----------:|----------:|-------------:|------------:|
| Q1      | P(Delay=yes | Weather=rain, RushHour=yes)           |   0.530 |   0.502 |      0.047 |        98 |     0.532 |        0.005 |        9800 |
| Q2      | P(Delay=yes | Roadworks=yes, PublicEvent=yes)       |   0.588 |   0.615 |      0.087 |        18 |     0.588 |        0.011 |        1686 |
| Q3      | P(Delay=yes | Weather=storm)                        |   0.612 |   0.635 |      0.040 |       105 |     0.610 |        0.004 |       10649 |
| Q4a     | P(Roadworks=yes | Congestion=high)                  |   0.372 |   0.368 |      0.028 |       176 |     0.373 |        0.003 |       17457 |
| Q4b     | P(Roadworks=yes | Congestion=high, PublicEvent=yes) |   0.213 |   0.227 |      0.040 |        66 |     0.213 |        0.004 |        6432 |
| Q5      | P(PublicEvent=yes | Delay=yes)                      |   0.191 |   0.193 |      0.019 |       294 |     0.190 |        0.002 |       29674 |
