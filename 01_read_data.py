"""Step 1: load the raw workbook and inspect its basic structure.

The compiled dataset is stored in the sheet "All_Data". Its real header sits in
the second spreadsheet row, so the file must be read with header=1; otherwise
every column name becomes "Unnamed" and the numbers are parsed as text.
"""

import pandas as pd

# Load the compiled dataset: one record per local heat transfer measurement
df = pd.read_excel("data/boiling_data.xlsx", sheet_name="All_Data", header=1)

# Overall size of the table: (number of records, number of fields)
print("Dataset shape (rows, columns):", df.shape)

# Column names, in file order
print("\nColumns:")
print(df.columns.tolist())

# First five records, to check that the values look sensible
print("\nFirst five rows:")
print(df.head())

# Data types: float64 for numeric fields, str for labels such as the fluid name
print("\nData types:")
print(df.dtypes)
