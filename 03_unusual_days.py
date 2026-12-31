"""Step 3: find days that differ from the person's usual routine.

Run after steps 1 and 2:  python 03_unusual_days.py
Saves in "output": daily_report.csv, unusual_day_summary.txt, unusual_day_detector.joblib
"""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from daily_routine import (BED_AREA, FEATURES, HISTORY_DAYS, compare, daily_routine, explain, learn_limits,
    sensor_problem, steps_from_usual)
from features import ROOM

TRAIN_DAYS, VALIDATION_DAYS = 154, 33    # same dates as step 2
MAX_VALIDATION_ALERTS = 3                # cutoffs allow at most 3 alerts in the 33 validation days
out = Path(sys.argv[1] if len(sys.argv) > 1 else "output")
events = pd.read_csv(out / "events_clean.csv.gz", parse_dates=["time"])
by_day = {d: g for d, g in events.groupby(events["time"].dt.normalize())}
routine = daily_routine(events)
days = list(routine.index)
history = {d: routine.iloc[i - HISTORY_DAYS:i] for i, d in enumerate(days) if i >= HISTORY_DAYS}
steps = pd.DataFrame({d: steps_from_usual(routine.loc[d], h) for d, h in history.items()}).T
train, val, test = days[HISTORY_DAYS:TRAIN_DAYS], days[TRAIN_DAYS:TRAIN_DAYS + VALIDATION_DAYS], days[TRAIN_DAYS + VALIDATION_DAYS:]

forest = IsolationForest(n_estimators=300, random_state=42).fit(steps.loc[train])
limits = learn_limits(steps.loc[train])
scorers = {"Simple threshold": lambda s: compare(s, limits).max(axis=1).to_numpy(),
           "Isolation Forest": lambda s: -forest.score_samples(s)}
cutoff = {n: np.sort(f(steps.loc[val]))[-MAX_VALIDATION_ALERTS - 1] for n, f in scorers.items()}

# Copies of the test days with a known change. The originals are never edited.
rng = np.random.default_rng(42)
def later_start(g, d):          # leaves the bedroom 3 hours later than on the real day
    hour, start = (g["time"] - d).dt.total_seconds() / 3600, routine.loc[d, "day_start_hour"]
    room = g["sensor"].map(ROOM)
    return g[~(room.notna() & ~room.isin(BED_AREA) & (hour >= 4) & (hour < start + 3))]
def fewer_kitchen_visits(g, d): # removes 70% of kitchen visits
    room = g["sensor"].map(ROOM).ffill()
    visit = (room != room.shift()).cumsum()
    kitchen = visit[room == "kitchen"].unique()
    drop = rng.choice(kitchen, int(0.7 * len(kitchen)), replace=False)
    return g[~(visit.isin(drop) & (g["sensor"].map(ROOM) == "kitchen"))]
def restless_night(g, d):       # adds 30 active minutes between 1 and 4 am
    minutes = np.sort(rng.choice(180, 30, replace=False))
    extra = pd.DataFrame({"time": d + pd.to_timedelta(60 + minutes, unit="min"),
                          "sensor": rng.choice(["M008", "M020", "M021"], 30), "value": "ON", "type": "motion"})
    return pd.concat([g, extra]).sort_values("time")
def long_inactivity(g, d):      # no movement for 8 hours, while temperature sensors still report
    hour, start = (g["time"] - d).dt.total_seconds() / 3600, routine.loc[d, "day_start_hour"] + 3
    return g[~(g["type"].isin(["motion", "door"]) & (hour >= start) & (hour < start + 8))]
def all_sensors_lost(g, d):     # nothing at all from 10 am to 4 pm
    return g[~(g["time"] - d).dt.total_seconds().between(10 * 3600, 16 * 3600)]
def kitchen_sensors_lost(g, d):
    return g[g["sensor"].map(ROOM) != "kitchen"]

lines = []
def say(text=""):
    print(text); lines.append(text)
say(f"Learns from {len(train)} days, cutoffs set on {len(val)} days, tested on {len(test)} days")
say(f"\n{'Alerts raised':36}{'Simple threshold':>18}{'Isolation Forest':>18}")
def row(name, s):
    hits = [int((f(s) > cutoff[n]).sum()) for n, f in scorers.items()]
    say(f"{name:36}" + "".join(f"{f'{h} of {len(s)}':>18}" for h in hits)); return hits
row("Validation days, unchanged", steps.loc[val])
row("Test days, unchanged", steps.loc[test])
paused = []
for part, part_days in [("validation", val), ("test", test)]:
    say(f"\nKnown changes inserted into copies of the {part} days: how many were caught")
    caught = []
    for change in [later_start, fewer_kitchen_visits, restless_night, long_inactivity]:
        copies = {d: change(by_day[d], d) for d in part_days}
        s = pd.DataFrame({d: steps_from_usual(daily_routine(c).loc[d], history[d]) for d, c in copies.items()}).T
        caught.append(row("  " + change.__name__.replace("_", " "), s))
        paused += [sensor_problem(c) != "" for c in copies.values()]
    say(f"{'  All changes':36}" + "".join(f"{f'{t} of {4 * len(part_days)}':>18}" for t in np.sum(caught, axis=0)))

say("\nSensor check (pauses the alert)")
for change in [all_sensors_lost, kitchen_sensors_lost]:
    found = sum(sensor_problem(change(by_day[d], d)) != "" for d in test)
    say(f"  {change.__name__.replace('_', ' ')}: {found} of {len(test)} found")
problems = {d: sensor_problem(by_day[d]) for d in days}
say(f"  unchanged days wrongly paused: {sum(p != '' for p in problems.values())} of {len(days)}")
say(f"  inserted-change days wrongly paused: {sum(paused)} of {len(paused)}")

CHOSEN = "Simple threshold"     # easier to explain, and caught at least as many validation changes
score = pd.Series(scorers[CHOSEN](steps), index=steps.index)
report = routine.round(2).copy()
report["score"] = score.round(2)
report["status"] = ["LEARNING" if d not in score else "CHECK SENSORS" if problems[d]
                    else "UNUSUAL" if score[d] > cutoff[CHOSEN] else "USUAL" for d in days]
report["reason"] = [problems[d] if report.loc[d, "status"] == "CHECK SENSORS"
                    else explain(routine.loc[d], history[d], compare(steps.loc[d], limits), cutoff[CHOSEN]) if report.loc[d, "status"] == "UNUSUAL" else "" for d in days]
report.to_csv(out / "daily_report.csv")
joblib.dump({"method": CHOSEN, "cutoff": cutoff, "limits": limits, "isolation_forest": forest, "columns": list(FEATURES)}, out / "unusual_day_detector.joblib", compress=3)
(out / "unusual_day_summary.txt").write_text("\n".join(lines) + "\n")
say(f"\nUnusual days in the test period ({CHOSEN}, cutoff {cutoff[CHOSEN]:.1f}):")
for d in test:
    if report.loc[d, "status"] == "UNUSUAL":
        say(f"  {d.date()}  {report.loc[d, 'reason']}")
