### Dispatcher on 10 plain-language requests (provider: offline)

_Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)_

|   # | request                                                                | expected   | chosen     | arguments                                                       | check   | verdict    |
|----:|:-----------------------------------------------------------------------|:-----------|:-----------|:----------------------------------------------------------------|:--------|:-----------|
|   1 | Deliver stop 3 first, then the other stops.                            | plan_route | plan_route | {"stops": [3, 1, 2], "fixed_order": true, "risk_aware": false}  | ok      | correct    |
|   2 | Is the east corridor risky now?                                        | query_risk | query_risk | {"zone": "east"}                                                | ok      | correct    |
|   3 | Plan the safest route to stops 1 and 2, avoiding risky zones.          | plan_route | plan_route | {"stops": [1, 2], "fixed_order": false, "risk_aware": true}     | ok      | correct    |
|   4 | Vehicle 3 just broke down in slot 7, fix the schedule.                 | reschedule | reschedule | {"event": "vehicle_breakdown", "slot": 7, "target": 3}          | ok      | correct    |
|   5 | What is the chance of a delay in the north zone in slot 8 if it rains? | query_risk | query_risk | {"zone": "north", "slot": 8, "weather": "rain"}                 | ok      | correct    |
|   6 | Simulate a day with configuration C1.                                  | simulate   | simulate   | {"config": "C1", "days": 1, "disruptions": true}                | ok      | correct    |
|   7 | The depot is closed for 2 slots starting at slot 2. Reschedule.        | reschedule | reschedule | {"event": "depot_outage", "slot": 2}                            | ok      | correct    |
|   8 | How would the full system C2 do today without disruptions?             | simulate   | simulate   | {"config": "C2", "days": 1, "disruptions": true}                | ok      | wrong_args |
|   9 | Send a van to stop 7.                                                  | ask/refuse | plan_route | {"stops": [1, 2, 3], "fixed_order": false, "risk_aware": false} | ok      | wrong_tool |
|  10 | Is the harbour district congested?                                     | ask/refuse | plan_route | {"stops": [1, 2, 3], "fixed_order": false, "risk_aware": false} | ok      | wrong_tool |
