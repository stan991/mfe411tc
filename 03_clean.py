"""Step 3: clean the dataset and save one tidy working table.

Two kinds of redundancy are removed. First, four columns duplicate information
that is already available elsewhere: saturation temperature in K and in C are
one-to-one with saturation pressure, pressure is recorded twice (Pa and MPa),
and the fluid name appears in a normalised and an as-published form. Second,
rows that are identical in every field are dropped.

The output is written to data/clean_data.csv and is the single input of all
later scripts.
"""

import pandas as pd

# Load the compiled dataset (header on the second row)
df = pd.read_excel("data/boiling_data.xlsx", sheet_name="All_Data", header=1)
print("Before cleaning:", df.shape)

# Drop the redundant columns: two unit conversions, one duplicate unit and the
# alternative spelling of the fluid name
drop_cols = ["T_sat_K", "T_sat_C", "P_sat_Pa", "refrigerant_original"]
df = df.drop(columns=drop_cols)
print("After dropping redundant columns:", df.shape)

# Drop exact duplicate records and reset the row index
df = df.drop_duplicates().reset_index(drop=True)
print("After removing duplicates:", df.shape)

# Save the tidy table used by every subsequent step (utf-8-sig keeps Excel happy)
df.to_csv("data/clean_data.csv", index=False, encoding="utf-8-sig")
print("Saved data/clean_data.csv")
print("Remaining columns:", df.columns.tolist())
