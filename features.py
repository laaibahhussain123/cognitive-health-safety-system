"""Shared by training and the dashboard: turns sensor events into 5-minute rows.

Room names come from Table 3 of https://pmc.ncbi.nlm.nih.gov/articles/PMC10857438/
"""
import numpy as np
import pandas as pd

WINDOW = "5min"
ROOM_SENSORS = {
    "kitchen": "M015 M016 M017 M018 M019",
    "living_room": "M009 M010 M012 M013 M020",
    "bedroom_1": "M001 M002 M003 M005 M006 M007",
    "bedroom_2": "M023 M024",
    "bathroom_1": "D003 M029 M031",
    "bathroom_2": "M004",
    "dining": "M014",
    "office": "M025 M026 M027 M028",
    "hall": "M008 M021 M022",
    "front_door": "M011 D001",
    "back_door": "D002",
    "garage_door": "M030 D004",
}
ROOM = {s: room for room, names in ROOM_SENSORS.items() for s in names.split()}
SENSORS = sorted(s for s in ROOM if s != "D003")   # D003 never appears in this file


def make_windows(events):
    """One row per 5 minutes. Uses only this window and earlier events, never later ones."""
    e = events[events["value"].isin(["ON", "OPEN"]) & events["sensor"].isin(ROOM)].copy()
    e["room"] = e["sensor"].map(ROOM)
    e["window"] = e["time"].dt.floor(WINDOW)
    grid = pd.date_range(events["time"].min().floor(WINDOW), events["time"].max().floor(WINDOW), freq=WINDOW)

    by_sensor = e.groupby(["window", "sensor"]).size().unstack(fill_value=0)
    x = by_sensor.reindex(index=grid, columns=SENSORS, fill_value=0).fillna(0)
    for room in ROOM_SENSORS:
        x["room_" + room] = x[[s for s in SENSORS if ROOM[s] == room]].sum(axis=1)
    rooms = ["room_" + r for r in ROOM_SENSORS]
    x["total_events"] = x[rooms].sum(axis=1)
    changed = e["room"] != e["room"].shift()
    x["room_changes"] = changed.groupby(e["window"]).sum().reindex(grid, fill_value=0)

    # What happened just before: the last 15 and 30 minutes, not counting this window
    before = x[rooms].shift(1).fillna(0)
    for n, name in [(3, "15min"), (6, "30min")]:
        x[[f"{r}_prev_{name}" for r in rooms]] = before.rolling(n, min_periods=1).sum()

    # Quiet windows still need a clue: how long since the last event, and in which room
    last = e.groupby("window").agg(t=("time", "max"), room=("room", "last")).reindex(grid).ffill()
    window_end = pd.Series(grid + pd.Timedelta(WINDOW), index=grid)
    x["quiet_minutes"] = ((window_end - last["t"]).dt.total_seconds() / 60).fillna(0)
    for room in ROOM_SENSORS:
        x["last_seen_" + room] = (last["room"] == room).astype(int)

    hour = grid.hour + grid.minute / 60
    x["hour_sin"], x["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    x.index.name = "window"
    return x.copy()


def label_windows(windows, activities, min_share=0.5):
    """Label a window only when one activity fills at least min_share of it."""
    size = pd.Timedelta(WINDOW)
    seconds = {}
    for a in activities.itertuples():
        for w in pd.date_range(a.start.floor(WINDOW), a.end, freq=WINDOW):
            s = (min(a.end, w + size) - max(a.start, w)).total_seconds()
            seconds[w, a.activity] = seconds.get((w, a.activity), 0) + s
    t = pd.Series(seconds).unstack(fill_value=0).reindex(windows.index, fill_value=0)
    return t.idxmax(axis=1).where(t.max(axis=1) >= min_share * size.total_seconds(), "Unknown")
