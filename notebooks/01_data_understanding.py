import pandas as pd

df = pd.read_csv(
    "../data/raw/student-mat.csv",
    sep=";"
)

print(df)
print(df.head())
print("Dataset Shape:", df.shape)
print(df.columns)

print(df.dtypes)
df.info()
print(df.describe())

print("\nCategorical Data Summary:")
print(df.describe(include="str"))

print("\nUnique values in categorical columns:")

categorical_columns = df.select_dtypes(include="str").columns

for col in categorical_columns:
    print(f"{col}: {df[col].unique()}")

    # 1. Categorical summary
print(df.describe(include="str"))

# 2. Unique values
print(df.nunique())

# 3. Frequency of students by gender
print(df["sex"].value_counts())