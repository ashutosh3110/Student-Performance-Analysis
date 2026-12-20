import pandas as pd

df = pd.read_csv(
    "../data/raw/student-mat.csv",
    sep=";"
)

print("Dataset loaded successfully!")

print("\nMissing Values:")

print(df.isnull().sum())

total_missing = df.isnull().sum().sum()

print("Total Missing Values:", total_missing)

missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

print(missing_percentage)

duplicate_count = df.duplicated().sum()

print("Duplicate Records:", duplicate_count)

print("\nData Types:")
print(df.dtypes)

print("\nGrade Validation:")

for col in ["G1", "G2", "G3"]:
    invalid = df[~df[col].between(0, 20)]
    print(f"{col} invalid records: {len(invalid)}")

    print("\n--- Numerical Range Validation ---")

range_rules = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, float("inf")),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20)
}

for column, (minimum, maximum) in range_rules.items():

    invalid_count = (
        ~df[column].between(minimum, maximum)
    ).sum()

    print(f"{column}: {invalid_count} invalid records")

    print("\n--- Categorical Value Validation ---")

categorical_columns = df.select_dtypes(
    include="str"
).columns

for column in categorical_columns:

    print(f"\n{column}:")
    print(df[column].value_counts())


print("\n--- Outlier Detection using IQR ---")

column = "absences"

Q1 = df[column].quantile(0.25)
Q3 = df[column].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df[column] < lower_limit) |
    (df[column] > upper_limit)
]

print("Column:", column)
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)
print("Number of Outliers:", len(outliers))

print("\nOutlier Records:")
print(outliers[["age", "absences", "G1", "G2", "G3"]])
