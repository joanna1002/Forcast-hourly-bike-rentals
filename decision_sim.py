"""Decision simulation
Run from the repo root: python3 decision_sim.py
Buffer q_tau calibrated on Sep 2012 test errors; policies scored on Oct-Dec 2012.
"""
import numpy as np
import pandas as pd

d = pd.read_csv("results/non_atemp_test_predictions.csv", parse_dates=["timestamp"])
cal = d[d.timestamp < "2012-10-01"]
ev = d[d.timestamp >= "2012-10-01"]

POLICIES = [
    ("Hist avg", "total_historical_average", False),
    ("Hist avg + buffer", "total_historical_average", True),
    ("ML", "total_selected", False),
    ("ML + buffer", "total_selected", True),
]


def simulate(u=1.5, tau=0.9, F=10**9):
    rows = {}
    for name, col, buffered in POLICIES:
        q = np.quantile(cal.cnt - cal[col], tau) if buffered else 0.0
        B = np.minimum(F, np.ceil(np.maximum(ev[col] + q, 0) / u))
        D = ev.cnt
        lost = np.maximum(D - u * B, 0)
        idle = np.maximum(B - D / u, 0)
        rows[name] = {
            "buffer_q": q,
            "lost": lost.sum(),
            "lost_pct": 100 * lost.sum() / D.sum(),
            "idle_bike_hours": idle.sum(),
            "service_level_pct": 100 * (lost == 0).mean(),
            "bike_hours": B.sum(),
        }
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    base = simulate()
    print("Base case (u=1.5, tau=0.9, fleet not binding)\n", base.round(1))
    print("\nCost = c * lost + idle (thousands)")
    for c in [1, 3, 5, 10]:
        print(c, ((c * base.lost + base.idle_bike_hours) / 1000).round(0).to_dict())
    for u in [1.0, 1.5, 2.0]:
        for tau in [0.8, 0.9, 0.95]:
            print(f"\nu={u} tau={tau}\n", simulate(u=u, tau=tau)[["lost_pct", "idle_bike_hours", "service_level_pct"]].round(1))
    for F in [300, 500, 700]:
        print(f"\nF={F}\n", simulate(F=F)[["lost_pct", "idle_bike_hours", "service_level_pct"]].round(1))
