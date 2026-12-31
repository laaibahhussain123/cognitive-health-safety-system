"""Weeks 3-5, part 1: train and test the activity model.

Run after 01_clean_data.py:  python 02_train_activity_model.py
Reads the "output" folder. Saves activity_model.joblib, activity_results.csv,
confusion_matrix.csv and activity_summary.txt in the same folder.
"""
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from features import ROOM_SENSORS, label_windows, make_windows

ACTIVITIES = ["Sleeping", "Relax", "Meal_Preparation", "Work", "Eating", "Bed_to_Toilet"]
# Left out: Enter_Home and Leave_Home (a few seconds long, so door sensors will handle them),
# Respirate (6 examples), Housekeeping and Wash_Dishes (none in the test days, so untestable).
TRAIN_DAYS, VALIDATION_DAYS = 154, 33     # the remaining 33 days are the test
UNKNOWN_BELOW = 0.7                       # chosen on the validation days

out = Path(sys.argv[1] if len(sys.argv) > 1 else "output")
events = pd.read_csv(out / "events_clean.csv.gz", parse_dates=["time"])
activities = pd.read_csv(out / "activities.csv", parse_dates=["start", "end"])

x = make_windows(events)
y = label_windows(x, activities[activities["activity"].isin(ACTIVITIES)])
day_number = (x.index.normalize() - x.index[0].normalize()).days
known = (y != "Unknown").to_numpy()
train = day_number < TRAIN_DAYS
val = (day_number >= TRAIN_DAYS) & (day_number < TRAIN_DAYS + VALIDATION_DAYS)
test = day_number >= TRAIN_DAYS + VALIDATION_DAYS
lines = []
def say(text=""):
    print(text)
    lines.append(str(text))
for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    d = x.index[part]
    say(f"{name}: {d[0].date()} to {d[-1].date()}, {(part & known).sum():,} labelled windows")

def forest(columns):
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    return model.fit(x.loc[train & known, columns], y[train & known])

def score(name, part, guess):
    f1 = f1_score(y[part & known], guess, labels=ACTIVITIES, average="macro", zero_division=0)
    say(f"  {name}: macro F1 {f1:.2f}, accuracy {accuracy_score(y[part & known], guess):.1%}")

# Simple rule: name the activity most often seen when this room is the busiest
rooms = ["room_" + r for r in ROOM_SENSORS]
busiest = x[rooms].idxmax(axis=1).where(x["total_events"] > 0, "quiet")
rule = y[train & known].groupby(busiest[train & known]).agg(lambda s: s.mode()[0])
rule_guess = busiest.map(rule).fillna("Relax")

context = [c for c in x if "_prev_" in c or c.startswith("last_seen_") or c == "quiet_minutes"]
now_only = [c for c in x if c not in context]
basic, model = forest(now_only), forest(list(x))
say("\nValidation days (used to choose the model)")
score("Simple room rule", val, rule_guess[val & known])
score("Random Forest, this window only", val, basic.predict(x.loc[val & known, now_only]))
score("Random Forest, with recent history", val, model.predict(x.loc[val & known]))

say("\nTest days (never used for any choice)")
truth, guess = y[test & known], model.predict(x.loc[test & known])
score("Simple room rule", test, rule_guess[test & known])
score("Random Forest, with recent history", test, guess)
say("\n" + classification_report(truth, guess, labels=ACTIVITIES, digits=2, zero_division=0))

sure = model.predict_proba(x.loc[test & known]).max(axis=1) >= UNKNOWN_BELOW
sure_unlabelled = model.predict_proba(x.loc[test & ~known]).max(axis=1) >= UNKNOWN_BELOW
say(f'If the screen shows "Unknown" below {UNKNOWN_BELOW:.0%} confidence:')
say(f"  labelled windows given a name: {sure.mean():.1%}, of which correct: {(guess == truth)[sure].mean():.1%}")
say(f"  unlabelled windows given a name (cannot be checked): {sure_unlabelled.mean():.1%} of {(test & ~known).sum():,}")

report = classification_report(truth, guess, labels=ACTIVITIES, output_dict=True, zero_division=0)
pd.DataFrame(report).T.loc[ACTIVITIES].round(3).to_csv(out / "activity_results.csv", index_label="activity")
pd.DataFrame(confusion_matrix(truth, guess, labels=ACTIVITIES), index=ACTIVITIES,
             columns=ACTIVITIES).to_csv(out / "confusion_matrix.csv", index_label="true \\ predicted")
joblib.dump({"model": model, "columns": list(x), "unknown_below": UNKNOWN_BELOW},
            out / "activity_model.joblib", compress=3)
(out / "activity_summary.txt").write_text("\n".join(lines) + "\n")
