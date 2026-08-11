# Import the function we created in micro_eda.py
from src.micro_eda import run_micro_eda 

# This is the path to your dataset
# 👉 Change this to your actual file path
file_path = "data/ai4i2020.csv"  


# Run the micro EDA pipeline
# This will internally:
# 1. Load dataset
# 2. Generate micro EDA profile
result = run_micro_eda(file_path)  


# Extract outputs from result
df = result["df"]                 # the loaded dataset
profile = result["profile"]      # the micro EDA output


# =========================
# PRINT RESULTS CLEANLY
# =========================

print("\n========== MICRO EDA OUTPUT ==========\n")

# Print dataset shape (rows, columns)
print(f"Shape: {profile['shape']}")

# Print column names
print("\nColumns:")
for col in profile["columns"]:
    print(f"- {col}")

# Print data types
print("\nData Types:")
for col, dtype in profile["dtypes"].items():
    print(f"{col}: {dtype}")

# Print unique value counts
print("\nUnique Value Counts:")
for col, count in profile["unique_counts"].items():
    print(f"{col}: {count}")

# Print missing values
print("\nMissing Values:")
for col, count in profile["missing_values"].items():
    print(f"{col}: {count}")

print("\n=====================================\n")