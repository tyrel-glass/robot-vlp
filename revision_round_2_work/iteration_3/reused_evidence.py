"""Recompute the paired contrasts and training/live motion proportions."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"iteration_2"/"results"
OUT = HERE/"results"


def summarize():
    table = pd.read_csv(OLD/"paired_live_by_run.csv")
    draws = np.load(OLD/"paired_draws.npy")
    assert draws.shape == (10000,9)
    comparisons = [("Deployed-history LSTM","Position EKF"),
                   ("Deployed-history LSTM","Calibrated position EKF"),
                   ("20-row LSTM","Calibrated 20-step estimator")]
    rows = []
    for metric in ("position_mm_median","heading_deg_median"):
        pivot = table.pivot(index="run", columns="method", values=metric).sort_index()
        for model, comparator in comparisons:
            delta = (pivot[model]-pivot[comparator]).to_numpy()
            low, high = np.quantile(delta[draws].mean(1), [.025,.975])
            rows.append(dict(metric=metric, model=model, comparator=comparator, n=len(delta),
                             mean=delta.mean(), low=low, high=high))
    contrasts = pd.DataFrame(rows)
    previous = pd.read_csv(OLD/"paired_intervals.csv")
    reused = contrasts.query("model == 'Deployed-history LSTM'").merge(
        previous, on=["metric","comparator"], validate="one_to_one")
    assert np.allclose(reused[["mean_x","low_x","high_x"]], reused[["mean_y","low_y","high_y"]])
    contrasts.to_csv(OUT/"paired_replay_contrasts.csv", index=False)
    motion = pd.read_csv(OLD/"motion_distribution.csv")
    train = motion[motion.condition.eq("Offline")].iloc[:8]
    live = motion[motion.condition.eq("Live")]
    assert (train.n.sum(),train.turns.sum(),live.n.sum(),live.turns.sum())==(12142,3561,2700,1485)
    rows = [("Archived LSTM fit runs 1–8",train),("Live scored rows",live)]
    rows.extend((name, live[live.run.str.endswith(name)]) for name in
                ["LSTM-controlled","VLP-controlled","Odometry-controlled"])
    rates = pd.DataFrame(dict(group=name,n=g.n.sum(),turns=g.turns.sum(),
                             percent=100*g.turns.sum()/g.n.sum()) for name,g in rows)
    rates.to_csv(OUT/"commanded_turn_rates.csv", index=False)
    return contrasts, rates


if __name__ == "__main__":
    for table in summarize():
        print(table.to_string(index=False))
