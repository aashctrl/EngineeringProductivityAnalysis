import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2_contingency
# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv("EmployeeProductivityandSatisfactionHRData.csv")
# -------------------------
# Explore Dataset
# -------------------------
print("FIRST 5 ROWS:")
print(df.head())
print("\nCOLUMN NAMES:")
print(df.columns)
print("\nDATA INFO:")
print(df.info())
print("\nMISSING VALUES:")
print(df.isnull().sum())
# -------------------------
# T-TEST
# Compare productivity between IT and HR
# -------------------------
it_scores = df[df["Department"] == "IT"]["Productivity"]
hr_scores = df[df["Department"] == "HR"]["Productivity"]
t_value, p_value = stats.ttest_ind(it_scores, hr_scores)
print("\n===== T-TEST RESULTS =====")
print("t-value:", t_value)
print("p-value:", p_value)
if p_value < 0.05:
    print("Result: Significant difference in productivity between IT and HR")
else:
    print("Result: No significant difference")
# -------------------------
# CHI-SQUARE TEST
# Department vs Satisfaction Level
# -------------------------
contingency_table = pd.crosstab(
    df["Department"],
    df["Satisfaction Rate"]
)
chi2, p, dof, expected = chi2_contingency(contingency_table)
print("\n===== CHI-SQUARE RESULTS =====")
print("chi-square value:", chi2)
print("p-value:", p)
print("degrees of freedom:", dof)
print("expected frequencies:\n", expected)
if p < 0.05:
    print("Result: Satisfaction depends on department")
else:
    print("Result: Satisfaction is independent of department")
# -------------------------
# CORRELATION TEST
# Projects Completed vs Productivity
# -------------------------
r = df["Projects Completed"].corr(df["Productivity"])
print("\n===== CORRELATION RESULTS =====")
print("Correlation coefficient (r):", r)
if r > 0:
    print("Positive relationship")
else:
    print("Negative relationship")
# -------------------------
# SCATTER PLOT
# -------------------------
plt.figure(figsize=(8, 6))
plt.scatter(df["Projects Completed"], df["Productivity"])
plt.xlabel("Projects Completed")
plt.ylabel("Productivity Score")
plt.title("Projects Completed vs Productivity")
plt.tight_layout()
plt.show()