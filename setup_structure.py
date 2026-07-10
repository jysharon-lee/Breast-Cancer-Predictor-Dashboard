import os
import shutil

dirs = [
    "configs",
    "data/raw",
    "data/processed",
    "data/external",
    "data/splits",
    "src/data",
    "src/models",
    "src/training",
    "src/evaluation",
    "src/utils",
    "notebooks",
    "scripts",
    "dashboard/pages",
    "dashboard/components",
    "dashboard/assets",
    "models",
    "tests"
]

base_dir = r"c:\Users\user\Documents\ML101\Breast-Cancer-Predictor-Dashboard"

for d in dirs:
    os.makedirs(os.path.join(base_dir, d), exist_ok=True)

# Move the CSV file
src_csv = os.path.join(base_dir, "Breast-Cancer-Dataset.csv")
dst_csv = os.path.join(base_dir, "data", "raw", "Breast-Cancer-Dataset.csv")

if os.path.exists(src_csv):
    shutil.move(src_csv, dst_csv)
    print(f"Moved dataset to {dst_csv}")
else:
    print("Dataset not found in root. Already moved?")

print("Project structure created successfully.")
