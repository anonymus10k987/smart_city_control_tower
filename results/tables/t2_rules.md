### CSP rules (variables X_p = (vehicle, slot))

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

| rule                   | scope            | condition                                                                         |
|:-----------------------|:-----------------|:----------------------------------------------------------------------------------|
| (a) window             | unary            | e_p <= s_p <= l_p (width 2 slots)                                                 |
| (b) class              | unary            | class(p) in caps(v_p); classes cold_chain, hazmat                                 |
| (c) capacity           | global per (v,s) | |{p : X_p = (v,s)}| <= 8                                                          |
| (d) travel             | global per (v,s) | shortest tour depot-parcels-depot with OEL cost(a,b) <= B = 213.8                 |
| (e) depot              | global per slot  | vehicles loading in slot s <= 2 docks                                             |
| (f) twist: tidal_fords | unary            | a ford-dependent address is never served in a high-tide slot (s mod 6 in {3,4,5}) |
