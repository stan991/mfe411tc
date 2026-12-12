"""Step 2: audit the dataset before any modelling.

The audit covers the items that the coursework report must discuss: size and
types, missing values, duplicate records, ranges of the numeric fields, the
cardinality of each column, the distribution of the working fluids, and the
number of independent sources. It also verifies that two pairs of columns carry
the same information in different units.
"""

import pandas as pd
import numpy as np

# Read the compiled dataset (header on the second row)
df = pd.read_excel("data/boiling_data.xlsx", sheet_name="All_Data", header=1)

# 1. Size and data types
print("1. Size and types")
print("Rows:", df.shape[0], " Columns:", df.shape[1])
print(df.dtypes.value_counts())

# 2. Missing values: expected to be zero for every field
print("\n2. Missing values per column")
print(df.isna().sum())

# 3. Exact duplicate rows
print("\n3. Duplicate rows")
print("Fully duplicated rows:", df.duplicated().sum())

# 4. Ranges of the numeric fields, to check physical plausibility
print("\n4. Value ranges of the numeric columns")
num = df.select_dtypes(include="number").columns
print(df[num].describe().T[["min", "50%", "max"]].round(3))

# 5. Number of distinct values per column
print("\n5. Distinct values per column")
print(df.nunique())

# 6. Distribution of records across working fluids
print("\n6. Records per working fluid")
print(df["refrigerant"].value_counts())

# 7. Number of independent sources
print("\n7. Number of sources")
print("Total source sheets:", df["source_sheet"].nunique())
print(df["source_sheet"].value_counts().head())

# 8. Check whether two column pairs are merely unit conversions of each other
print("\n8. Are these columns redundant?")
print("Max |T_sat_C - (T_sat_K - 273.15)|:",
      (df["T_sat_C"] - (df["T_sat_K"] - 273.15)).abs().max())
print("Max |P_sat_Pa - P_sat_MPa * 1e6|:",
      (df["P_sat_Pa"] - df["P_sat_MPa"] * 1e6).abs().max())
