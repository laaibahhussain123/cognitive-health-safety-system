# Cognitive Health Monitoring and Safety System for Individuals with Cognitive Impairment Using Machine Learning

Learns a person's normal daily routine from recorded home sensors and points out unusual days
for a caregiver to check. It does not diagnose any condition.

## Files
- `aruba.txt`: 220 days of recorded sensor data from one real home
- `01_clean_data.py`: step 1, cleans the data
- `02_train_activity_model.py`: step 2, trains and tests the activity model
- `03_unusual_days.py`: step 3, finds days that differ from the usual routine
- `features.py` and `daily_routine.py`: helpers. You do not run them yourself
- `requirements.txt`: the Python libraries to install

## How to run
On a Mac, type `python3` instead of `python`.

    python -m pip install -r requirements.txt
    python 01_clean_data.py
    python 02_train_activity_model.py
    python 03_unusual_days.py

Results appear in a new folder called `output`.

## Credit
Data: CASAS Smart Home dataset (Aruba), https://zenodo.org/records/17180309, CC BY 4.0.
It is not uploaded to GitHub because the file is large. Download it from that link.
Room names: Table 3 of https://pmc.ncbi.nlm.nih.gov/articles/PMC10857438/
