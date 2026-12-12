"""
Week 1 HR Data Collection, Cleaning, Validation and Basic Inferential Statistics
Dataset is simulated for educational use. Run: python hr_cleaning_analysis.py
Requirements: pandas, numpy, scipy
"""
import numpy as np
import pandas as pd
from scipy import stats

# 1. Load the raw HR dataset
df = pd.read_csv("hr_raw_dataset.csv")

# 2. Standardize text fields
df["Employee_ID"] = df["Employee_ID"].astype(str).str.strip().str.upper()
for col in ["Department", "Gender", "Work_Location", "Attrition"]:
    df[col] = df[col].astype("string").str.strip().str.title()
df["Department"] = df["Department"].replace({"Hr": "HR"})

# 3. Convert columns to correct data types
df["Hire_Date"] = pd.to_datetime(df["Hire_Date"], format="%d-%m-%Y", errors="coerce")
numeric_cols = ["Age", "Annual_Salary_INR", "Performance_Rating",
                "Job_Satisfaction", "Absence_Days", "Training_Hours"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Identify invalid values using reasonable validation ranges
df.loc[~df["Age"].between(18, 65), "Age"] = np.nan
df.loc[~df["Performance_Rating"].between(1, 5), "Performance_Rating"] = np.nan
df.loc[~df["Job_Satisfaction"].between(1, 5), "Job_Satisfaction"] = np.nan
df.loc[~df["Absence_Days"].between(0, 30), "Absence_Days"] = np.nan
df.loc[~df["Training_Hours"].between(0, 100), "Training_Hours"] = np.nan
df.loc[df["Annual_Salary_INR"] <= 0, "Annual_Salary_INR"] = np.nan

# 5. Remove duplicate employees (one record per Employee_ID)
df = df.drop_duplicates(subset=["Employee_ID"], keep="first").copy()

# 6. Impute missing numerical values with column medians
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# 7. Impute missing categorical values with the most frequent category
for col in ["Department", "Gender", "Work_Location", "Attrition"]:
    mode = df[col].mode(dropna=True)
    df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

# 8. Fill missing dates with the median date and standardize date format
df["Hire_Date"] = df["Hire_Date"].fillna(df["Hire_Date"].dropna().median())
df["Hire_Date"] = df["Hire_Date"].dt.strftime("%Y-%m-%d")

# 9. Standardize numeric display
df["Age"] = df["Age"].round().astype(int)
for col in ["Performance_Rating", "Job_Satisfaction", "Absence_Days", "Training_Hours"]:
    df[col] = df[col].round(1)
df["Annual_Salary_INR"] = df["Annual_Salary_INR"].round().astype(int)

# 10. Validate and export
assert df["Employee_ID"].is_unique, "Duplicate employee IDs remain"
assert df.isna().sum().sum() == 0, "Missing values remain"
assert df["Age"].between(18, 65).all()
assert df["Performance_Rating"].between(1, 5).all()
df = df.sort_values("Employee_ID").reset_index(drop=True)
df.to_csv("hr_cleaned_dataset.csv", index=False)

# 11. Descriptive statistics
print(df[["Age", "Annual_Salary_INR", "Performance_Rating",
          "Job_Satisfaction", "Absence_Days", "Training_Hours"]].describe())

# 12. Inferential statistics: Pearson correlation
r, p = stats.pearsonr(df["Job_Satisfaction"], df["Performance_Rating"])
print(f"Pearson correlation: r={r:.3f}, p={p:.4f}")

# 13. Welch independent-samples t-test: satisfaction by attrition group
left = df.loc[df["Attrition"] == "Yes", "Job_Satisfaction"]
stayed = df.loc[df["Attrition"] == "No", "Job_Satisfaction"]
t_stat, p_value = stats.ttest_ind(left, stayed, equal_var=False)
print(f"Welch t-test: t={t_stat:.3f}, p={p_value:.4f}")

# 14. Chi-square test: department and attrition
table = pd.crosstab(df["Department"], df["Attrition"])
chi2, p_chi, dof, expected = stats.chi2_contingency(table)
print(f"Chi-square: chi2={chi2:.3f}, df={dof}, p={p_chi:.4f}")
