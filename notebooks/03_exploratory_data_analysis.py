
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("../data/raw/student-mat.csv", sep=";")

print("Dataset loaded successfully!")

# Basic dataset information
print("\nDataset Shape:")
print(df.shape)

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Target variable analysis
print("\nFinal Grade Analysis:")

print("Average Final Grade:", df["G3"].mean())
print("Median Final Grade:", df["G3"].median())
print("Minimum Final Grade:", df["G3"].min())
print("Maximum Final Grade:", df["G3"].max())

print("\nGrade Distribution:")
print(df["G3"].value_counts().sort_index())


# ==================================
# Grade Distribution Visualization
# ==================================

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="G3",
    order=sorted(df["G3"].unique())
)

plt.title("Distribution of Students' Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()



# ==================================
# Average Grade by Gender
# ==================================

print("\n--- Average Final Grade by Gender ---")

gender_analysis = df.groupby("sex")["G3"].mean()

print(gender_analysis)



# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="sex",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Average Final Grade by Gender")
# plt.xlabel("Gender")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()



# ==================================
# Study Time vs Academic Performance
# ==================================

print("\n--- Average Grade by Study Time ---")

study_analysis = df.groupby("studytime")["G3"].agg(
    ["count", "mean", "median"]
)

print(study_analysis)

# plt.figure(figsize=(9, 5))

# sns.barplot(
#     data=df,
#     x="studytime",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Study Time vs Average Final Grade")
# plt.xlabel("Weekly Study Time Category")
# plt.ylabel("Average Final Grade")

# plt.xticks(
#     ticks=[0, 1, 2, 3],
#     labels=["<2 hours", "2-5 hours", "5-10 hours", ">10 hours"]
# )

# plt.tight_layout()
# plt.show()

# ==================================
# Absences vs Academic Performance
# ==================================

print("\n--- Absences vs Final Grade ---")

correlation = df["absences"].corr(df["G3"])

print("Correlation:", correlation)

# plt.figure(figsize=(9, 5))

# sns.regplot(
#     data=df,
#     x="absences",
#     y="G3",
#     scatter_kws={"alpha": 0.6}
# )

# plt.title("Absences vs Final Grade")
# plt.xlabel("Number of Absences")
# plt.ylabel("Final Grade (G3)")

# plt.tight_layout()
# plt.show()
# ==================================
# Previous Failures vs Final Grade
# ==================================

print("\n--- Previous Failures Analysis ---")

failure_analysis = df.groupby("failures")["G3"].agg(
    ["count", "mean", "median"]
)

print(failure_analysis)

# plt.figure(figsize=(9, 5))

# sns.barplot(
#     data=df,
#     x="failures",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Previous Failures vs Average Final Grade")
# plt.xlabel("Number of Previous Failures")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()



# ==================================
# Mother's Education vs Final Grade
# ==================================

print("\n--- Mother's Education Analysis ---")

mother_analysis = df.groupby("Medu")["G3"].agg(
    ["count", "mean", "median"]
)

print(mother_analysis)


# ==================================
# Father's Education vs Final Grade
# ==================================

print("\n--- Father's Education Analysis ---")

father_analysis = df.groupby("Fedu")["G3"].agg(
    ["count", "mean", "median"]
)

print(father_analysis)

# plt.figure(figsize=(9, 5))

# sns.barplot(
#     data=df,
#     x="Medu",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Mother's Education vs Average Final Grade")
# plt.xlabel("Mother's Education Level")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(9, 5))

# sns.barplot(
#     data=df,
#     x="Fedu",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Father's Education vs Average Final Grade")
# plt.xlabel("Father's Education Level")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()

# ==================================
# School Support vs Final Grade
# ==================================

print("\n--- School Support Analysis ---")

school_support_analysis = df.groupby("schoolsup")["G3"].agg(
    ["count", "mean", "median"]
)

print(school_support_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="schoolsup",
#     y="G3",
#     estimator="mean"
# )

# plt.title("School Support vs Average Final Grade")
# plt.xlabel("Extra Educational Support")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()

# ==================================
# Family Support vs Final Grade
# ==================================

print("\n--- Family Support Analysis ---")

family_support_analysis = df.groupby("famsup")["G3"].agg(
    ["count", "mean", "median"]
)

print(family_support_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="famsup",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Family Support vs Average Final Grade")
# plt.xlabel("Family Educational Support")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()

# ==================================
# Paid Classes vs Final Grade
# ==================================

print("\n--- Paid Classes Analysis ---")

paid_analysis = df.groupby("paid")["G3"].agg(
    ["count", "mean", "median"]
)

print(paid_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="paid",
#     y="G3",
#     estimator="mean"
# )

# plt.title("Extra Paid Classes vs Average Final Grade")
# plt.xlabel("Extra Paid Classes")
# plt.ylabel("Average Final Grade")

# plt.tight_layout()
# plt.show()


# ==================================
# Correlation Analysis
# ==================================

print("\n--- Correlation Analysis ---")

correlation_columns = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "G3"
]

correlation_matrix = df[correlation_columns].corr()

print("\nCorrelation with Final Grade (G3):")

grade_correlation = correlation_matrix["G3"].sort_values(
    ascending=False
)

print(grade_correlation)


# ==================================
# Correlation Heatmap
# ==================================

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Student Performance")

plt.tight_layout()
plt.show()
print("\n--- School-wise Final Grade Analysis ---")

school_analysis = df.groupby("school")["G3"].agg(
    ["count", "mean", "median"]
)

print(school_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="school",
#     y="G3",
#     errorbar=None
# )

# plt.title("Average Final Grade by School")
# plt.xlabel("School")
# plt.ylabel("Average Final Grade")

# plt.savefig("../outputs/charts/school_grade_analysis.png")

# plt.show()
print("\n--- Age-wise Final Grade Analysis ---")

age_analysis = df.groupby("age")["G3"].agg(
    ["count", "mean", "median"]
)

print(age_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="age",
#     y="G3",
#     errorbar=None
# )

# plt.title("Average Final Grade by Age")
# plt.xlabel("Student Age")
# plt.ylabel("Average Final Grade")

# plt.savefig("../outputs/charts/age_grade_analysis.png")

# plt.show()

print("\n--- Internet Access Analysis ---")

internet_analysis = df.groupby("internet")["G3"].agg(
    ["count", "mean", "median"]
)

print(internet_analysis)

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=df,
#     x="internet",
#     y="G3",
#     errorbar=None
# )

# plt.title("Internet Access vs Average Final Grade")
# plt.xlabel("Internet Access")
# plt.ylabel("Average Final Grade")

# plt.savefig("../outputs/charts/internet_grade_analysis.png")

# plt.show()

print("\n--- Activities Analysis ---")

activities_analysis = df.groupby("activities")["G3"].agg(
    ["count", "mean", "median"]
)

print(activities_analysis)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="activities",
    y="G3",
    errorbar=None
)

plt.title("Extra Activities vs Average Final Grade")
plt.xlabel("Participation in Extra Activities")
plt.ylabel("Average Final Grade")

plt.savefig("../outputs/charts/activities_grade_analysis.png")

plt.show()