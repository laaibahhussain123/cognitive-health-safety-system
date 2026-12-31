"""Week 1: clean the Aruba smart-home file and check its quality.

Data: CASAS Aruba, https://zenodo.org/records/17180309 (CC BY 4.0, please cite)
Run:  python 01_clean_data.py aruba.txt
Makes, in the "output" folder:
  events_clean.csv.gz  one row per sensor event, with the activity label
  activities.csv       one row per labelled activity (start, end, minutes)
  activity_counts.csv  how often each activity happens, and on how many days
  daily_quality.csv    one row per day: events, longest gap, OK or CHECK
"""
import sys
from pathlib import Path
import pandas as pd

GAP_HOURS = 12     # our own choice: a silence longer than this is flagged
source = Path(sys.argv[1] if len(sys.argv) > 1 else "aruba.txt")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "output")
out.mkdir(exist_ok=True)

# 1. Read each line: date, time, sensor, value, and sometimes "Activity begin/end"
rows = [line.split() for line in open(source) if line.strip()]
good = [r for r in rows if len(r) in (4, 6)]
print(f"Lines read: {len(rows):,}   unreadable lines skipped: {len(rows) - len(good)}")
df = pd.DataFrame([r + [None, None] if len(r) == 4 else r for r in good],
                  columns=["date", "clock", "sensor", "value", "activity_mark", "edge"])
df["time"] = pd.to_datetime(df["date"] + " " + df["clock"], format="ISO8601")
print("Rows out of time order (now sorted):", int((df["time"].diff() < pd.Timedelta(0)).sum()))
df = df.sort_values("time", kind="stable").reset_index(drop=True)
df["type"] = df["sensor"].str[0].map({"M": "motion", "D": "door", "T": "temperature"}).fillna("other")
# A few values have stray characters (such as "ONc" or "OFF5"). Fix them.
fixed = df["value"].str.extract(r"^(ON|OFF|OPEN|CLOSE)", expand=False)
odd = df["type"].isin(["motion", "door"]) & fixed.notna() & (fixed != df["value"])
df.loc[odd, "value"] = fixed[odd]
print("Values with stray characters fixed:", int(odd.sum()))

# 2. Match every "begin" with its "end"
open_at, acts, unmatched = {}, [], 0
for i, name, edge in df.loc[df["edge"].notna(), ["activity_mark", "edge"]].itertuples():
    if edge == "begin":
        unmatched += name in open_at
        open_at[name] = i
    elif name in open_at:
        acts.append((name, open_at.pop(name), i))
    else:
        unmatched += 1
unmatched += len(open_at)
acts = pd.DataFrame(acts, columns=["activity", "first", "last"]).sort_values("first")
acts["start"] = df["time"].to_numpy()[acts["first"]]
acts["end"] = df["time"].to_numpy()[acts["last"]]
acts["minutes"] = (acts["end"] - acts["start"]).dt.total_seconds() / 60
print(f"Activities matched: {len(acts):,}   begin/end marks without a partner: {unmatched}")

# 3. Label events. No label means "Unknown". If two overlap, the later start wins.
label, overlap = ["Unknown"] * len(df), 0
for a in acts.itertuples():
    overlap += any(x != "Unknown" for x in label[a.first:a.last + 1])
    label[a.first:a.last + 1] = [a.activity] * (a.last - a.first + 1)
df["activity"] = label
print("Activities overlapping an earlier one:", overlap)
print(f"Events with a label: {(df['activity'] != 'Unknown').mean():.1%}")

# 4. Daily quality. Only motion and door events count; temperature can hide a gap.
df["day"] = df["time"].dt.normalize()
moves = df[df["type"].isin(["motion", "door"])].copy()
moves["gap"] = moves["time"].diff().dt.total_seconds() / 3600
days = pd.date_range(df["day"].min(), df["day"].max(), name="day")
daily = pd.DataFrame({
    "motion_door_events": moves.groupby("day").size(),
    "longest_gap_hours": moves.groupby("day")["gap"].max().round(1),
    "activities_started": acts.groupby(acts["start"].dt.normalize()).size(),
}).reindex(days)
daily[["motion_door_events", "activities_started"]] = daily[["motion_door_events", "activities_started"]].fillna(0).astype(int)
bad = daily["longest_gap_hours"].isna() | (daily["longest_gap_hours"] > GAP_HOURS)
daily["status"] = bad.map({True: "CHECK", False: "OK"})

counts = acts.groupby("activity").agg(times=("activity", "size"),
    days=("start", lambda s: s.dt.date.nunique()), typical_minutes=("minutes", "median")
    ).round(1).sort_values("times", ascending=False)

df[["time", "sensor", "type", "value", "activity"]].to_csv(out / "events_clean.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
acts[["activity", "start", "end", "minutes"]].to_csv(out / "activities.csv", index=False)
counts.to_csv(out / "activity_counts.csv")
daily.to_csv(out / "daily_quality.csv")

print(f"\nDates: {days[0].date()} to {days[-1].date()} ({len(days)} calendar days)")
print("Days with at least one labelled activity:", int((daily["activities_started"] > 0).sum()))
print("\n", counts, sep="")
print("\nDays to check:\n", daily[bad].to_string() if bad.any() else "none", sep="")
