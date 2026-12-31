"""Helper for step 3 and the dashboard: describes each day in six numbers.
You do not run this file yourself."""
import numpy as np
import pandas as pd
from features import ROOM

HISTORY_DAYS = 30       # "usual" means the 30 days before
BED_AREA = {"bedroom_1", "bathroom_2"}
MAX_FEED_GAP_HOURS = 3  # all sensors together were never this silent before the test days
MAIN_ROOMS = ["kitchen", "living_room", "bedroom_1"]   # used every day in this home

# name: (words for the screen, smallest change that counts as one step, compare as a ratio?)
FEATURES = {
    "day_start_hour": ("First movement outside the bedroom", 0.5, False),
    "kitchen_visits": ("Kitchen visits", 0.25, True),
    "kitchen_minutes": ("Active kitchen minutes", 0.25, True),
    "night_active_minutes": ("Active minutes between 1 and 5 am", 5, False),
    "longest_quiet_hours": ("Longest quiet spell in hours", 1, False),
    "room_changes": ("Room changes", 0.25, True),
}


def daily_routine(events):
    e = events[events["value"].isin(["ON", "OPEN"]) & events["sensor"].isin(ROOM)][["time", "sensor"]].copy()
    e["room"] = e["sensor"].map(ROOM)
    e["day"] = e["time"].dt.normalize()
    e["hour"] = (e["time"] - e["day"]).dt.total_seconds() / 3600
    # Repeated motion in one room is one visit. A new visit starts when the room changes.
    visit = e[(e["room"] != e["room"].shift()) | (e["day"] != e["day"].shift())]
    out_of_bed = e[~e["room"].isin(BED_AREA)]
    d = pd.DataFrame(index=pd.DatetimeIndex(sorted(events["time"].dt.normalize().unique()), name="day"))
    d["day_start_hour"] = out_of_bed[out_of_bed["hour"] >= 4].groupby("day")["hour"].min()
    d["kitchen_visits"] = visit[visit["room"] == "kitchen"].groupby("day").size()
    kitchen = e[e["room"] == "kitchen"]
    d["kitchen_minutes"] = kitchen["time"].dt.floor("min").groupby(kitchen["day"]).nunique()
    night = out_of_bed[out_of_bed["hour"].between(1, 5)]
    d["night_active_minutes"] = night["time"].dt.floor("min").groupby(night["day"]).nunique()
    awake = e[e["hour"] >= e["day"].map(d["day_start_hour"])]
    gap = awake.groupby("day")["hour"].diff().groupby(awake["day"]).max()
    d["longest_quiet_hours"] = pd.concat([gap, 24 - awake.groupby("day")["hour"].max()], axis=1).max(axis=1)
    d["room_changes"] = visit.groupby("day").size()
    return d[list(FEATURES)].fillna({"day_start_hour": 24, "longest_quiet_hours": 24}).fillna(0)


def steps_from_usual(day_values, history):
    """How many 'steps' of normal day-to-day change each number is from usual."""
    ratio = [f for f in FEATURES if FEATURES[f][2]]
    today, past = day_values.astype(float).copy(), history.astype(float).copy()
    today[ratio], past[ratio] = np.log1p(today[ratio]), np.log1p(past[ratio])
    usual = past.median()
    spread = 1.4826 * (past - usual).abs().median()
    smallest = pd.Series({f: FEATURES[f][1] for f in FEATURES})
    return (today - usual) / spread.clip(lower=smallest)


def learn_limits(steps):
    """The 5% largest rises and falls of each number in the training days. Rises and falls
    get their own limit, because visitors raise kitchen visits often but few things lower them."""
    return {"up": steps.quantile(0.95).clip(lower=1.5), "down": (-steps.quantile(0.05)).clip(lower=1.5)}


def compare(steps, limits):
    """Each number's step divided by its limit, so above 1 is already rare."""
    return np.maximum(steps / limits["up"], -steps / limits["down"])


def explain(day_values, history, size, cutoff):
    """Plain-language reasons, largest difference first."""
    show = lambda f, v: f"{int(v):02d}:{int(v % 1 * 60):02d}" if f == "day_start_hour" else f"{v:.0f}"
    order = size.sort_values(ascending=False)
    return "; ".join(f"{FEATURES[f][0]}: {show(f, day_values[f])}, usually about {show(f, history[f].median())}"
                     for f in order.index[order > cutoff][:3])


def sensor_problem(day_events):
    """A silent sensor and a quiet room look alike, so check the sensors before any alert."""
    day = day_events["time"].iloc[0].normalize()
    edges = [pd.Series([day]), day_events["time"], pd.Series([day + pd.Timedelta(days=1)])]
    gap = pd.concat(edges).diff().max().total_seconds() / 3600
    if gap > MAX_FEED_GAP_HOURS:
        return f"All sensors were silent for {gap:.1f} hours"
    seen = set(day_events["sensor"].map(ROOM).dropna())
    missing = [r.replace("_", " ") for r in MAIN_ROOMS if r not in seen]
    return "No signal all day from: " + ", ".join(missing) if missing else ""
