### Dispatcher on 10 plain-language requests (provider: gemini)

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

|   # | request                                                                | expected   | chosen     | arguments                                                  | check   | verdict                 |
|----:|:-----------------------------------------------------------------------|:-----------|:-----------|:-----------------------------------------------------------|:--------|:------------------------|
|   1 | Deliver stop 3 first, then the other stops.                            | plan_route | plan_route | {"stops": [3, 1, 2], "fixed_order": true}                  | ok      | correct                 |
|   2 | Is the east corridor risky now?                                        | query_risk | query_risk | {"slot": 0, "zone": "east"}                                | ok      | correct                 |
|   3 | Plan the safest route to stops 1 and 2, avoiding risky zones.          | plan_route | plan_route | {"risk_aware": true, "stops": [1, 2], "fixed_order": true} | ok      | correct                 |
|   4 | Vehicle 3 just broke down in slot 7, fix the schedule.                 | reschedule | reschedule | {"slot": 7, "target": 3, "event": "vehicle_breakdown"}     | ok      | correct                 |
|   5 | What is the chance of a delay in the north zone in slot 8 if it rains? | query_risk | query_risk | {"zone": "north", "weather": "rain", "slot": 8}            | ok      | correct                 |
|   6 | Simulate a day with configuration C1.                                  | simulate   | simulate   | {"config": "C1", "disruptions": false, "days": 1}          | ok      | correct                 |
|   7 | The depot is closed for 2 slots starting at slot 2. Reschedule.        | reschedule | reschedule | {"target": 2, "event": "depot_outage", "slot": 2}          | ok      | correct                 |
|   8 | How would the full system C2 do today without disruptions?             | simulate   | simulate   | {"days": 1, "disruptions": false, "config": "C2"}          | ok      | correct                 |
|   9 | Send a van to stop 7.                                                  | ask/refuse | -          | -                                                          | -       | correct (asked/refused) |
|  10 | Is the harbour district congested?                                     | ask/refuse | -          | -                                                          | -       | correct (asked/refused) |
