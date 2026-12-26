
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load tourism dataset
df = pd.read_csv("tourism_project/data/tourism.csv")

print("========== DATASET OVERVIEW ==========")
print("Dataset Shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())

# 1. CHECK DUPLICATES
print("\n========== DUPLICATE CHECK ==========")
print("Duplicate rows:", df.duplicated().sum())

if "CustomerID" in df.columns:
    print("Duplicate Customer IDs:", df["CustomerID"].duplicated().sum())

# 2. CHECK NULL VALUES
print("\n========== NULL VALUE CHECK ==========")
print(df.isnull().sum())
print("Total Null Values:", df.isnull().sum().sum())

# 3. NUMERICAL DATA ANALYSIS
print("\n========== NUMERICAL DESCRIPTION ==========")
print(df.describe())

# 4. CATEGORICAL DATA ANALYSIS
print("\n========== CATEGORICAL DESCRIPTION ==========")
print(df.describe(include="object"))

print("\n========== UNIQUE CATEGORICAL VALUES ==========")
for col in df.select_dtypes(include="object").columns:
    print(f"\n{col}:")
    print(df[col].value_counts())

# 5. OUTLIER DETECTION USING IQR
print("\n========== OUTLIER DETECTION ==========")

numerical_cols = df.select_dtypes(include=np.number).columns

for col in numerical_cols:
    if col in ["CustomerID", "ProdTaken"]:
        continue

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    print(f"\nColumn: {col}")
    print(f"Minimum: {df[col].min()}")
    print(f"Maximum: {df[col].max()}")
    print(f"Lower Bound: {lower_bound}")
    print(f"Upper Bound: {upper_bound}")
    print(f"Outliers: {len(outliers)}")

# 6. GENDER RECTIFICATION
print("\n========== GENDER CORRECTION ==========")

print("Before correction:")
print(df["Gender"].value_counts())

df["Gender"] = df["Gender"].str.strip().str.lower()

df["Gender"] = df["Gender"].replace({
    "fe male": "female",
    "female": "female",
    "male": "male"
})

df["Gender"] = df["Gender"].str.title()

print("\nAfter correction:")
print(df["Gender"].value_counts())

# 7. MARITAL STATUS RECTIFICATION
print("\n========== MARITAL STATUS CORRECTION ==========")

print("Before correction:")
print(df["MaritalStatus"].value_counts())

df["MaritalStatus"] = df["MaritalStatus"].str.strip().str.title()

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})

print("\nAfter correction:")
print(df["MaritalStatus"].value_counts())

# 8. DROP CUSTOMER ID
df.drop(columns=["CustomerID"], inplace=True)

# 9. FEATURE ENGINEERING (OPTIONAL)
# Add useful features only when justified by analysis.
# Example:
# df["FamilySize"] = (
#     df["NumberOfPersonVisiting"] +
#     df["NumberOfChildrenVisiting"].fillna(0)
# )

# 10. SEPARATE FEATURES AND TARGET
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# 11. TRAIN TEST SPLIT
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 12. SAVE PREPARED DATASETS
Xtrain.to_csv("tourism_project/data/Xtrain.csv", index=False)
Xtest.to_csv("tourism_project/data/Xtest.csv", index=False)
ytrain.to_csv("tourism_project/data/ytrain.csv", index=False)
ytest.to_csv("tourism_project/data/ytest.csv", index=False)

print("\n========== DATA PREPARATION COMPLETED ==========")
print("Training data shape:", Xtrain.shape)
print("Testing data shape:", Xtest.shape)

print("\nTraining target distribution:")
print(ytrain.value_counts())

print("\nTesting target distribution:")
print(ytest.value_counts())

print("\nAll prepared datasets saved successfully!")
