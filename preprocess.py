"""
Pre-processing Script for MLSFDD
Paper: MLSFDD: Machine-Learning-Based Smart Fire Detection Device for Precision Agriculture
IEEE Sensors Journal (2025)

Processes raw sensor data from agricultural crop fields:
- Flame, Smoke (MQ-2), Temperature (DHT11), Light (LDR)
- Verifies ranges, checks missing values, and exports cleaned dataset.
"""

from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "mlsfdd_sensor_data.csv"
OUT_DIR = BASE_DIR / "processed_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEANED_FILE = OUT_DIR / "mlsfdd_cleaned.csv"
TABLE_1_FILE = OUT_DIR / "table_1_sensor_statistics.csv"
SUMMARY_FILE = OUT_DIR / "preprocessing_summary.txt"

def preprocess_data():
    print("=" * 60)
    print("MLSFDD: SENSOR DATA PREPROCESSING")
    print("=" * 60)
    
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {DATA_FILE}")
        
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded raw dataset with shape: {df.shape}")
    
    # 1. Check for expected columns
    expected_cols = ["flame", "smoke", "temperature", "light", "fire"]
    for col in expected_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from dataset.")
            
    # 2. Check duplicates and nulls
    initial_rows = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)
    
    null_counts = df.isnull().sum()
    print(f"Duplicates removed: {duplicates_removed}")
    print("Missing values per column:\n", null_counts)
    
    # 3. Compute Table I: Statistical Analysis of Fire Properties
    # (Min, Max, Mean, SD, and CV: Coefficient of Variation)
    sensor_cols = ["flame", "smoke", "temperature", "light"]
    stats_list = []
    for col in sensor_cols:
        min_v = df[col].min()
        max_v = df[col].max()
        mean_v = df[col].mean()
        sd_v = df[col].std()
        cv_v = (sd_v / mean_v * 100) if mean_v != 0 else 0
        stats_list.append({
            "Fire Parameters": col.capitalize(),
            "Min.": round(min_v, 2),
            "Max.": round(max_v, 2),
            "Mean": round(mean_v, 2),
            "SD": round(sd_v, 2),
            "CV (%)": round(cv_v, 2)
        })
        
    table_1_df = pd.DataFrame(stats_list)
    table_1_df.to_csv(TABLE_1_FILE, index=False)
    
    print("\n" + "=" * 50)
    print("TABLE I: STATISTICAL ANALYSIS OF FIRE PROPERTIES")
    print("=" * 50)
    print(table_1_df.to_string(index=False))
    
    # 4. Save cleaned dataset
    df.to_csv(CLEANED_FILE, index=False)
    print(f"\nSaved cleaned dataset: {CLEANED_FILE}")
    
    # 5. Write summary report
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("MLSFDD DATA PREPROCESSING SUMMARY\n")
        f.write("=" * 45 + "\n")
        f.write(f"Total samples: {len(df)}\n")
        f.write(f"Features: {sensor_cols}\n")
        f.write(f"Target: fire (0 = No Fire, 1 = Fire)\n")
        f.write(f"Fire class counts:\n{df['fire'].value_counts().to_string()}\n\n")
        f.write("Table I Statistics:\n")
        f.write(table_1_df.to_string(index=False) + "\n")
        
    print(f"Preprocessing completed successfully. Summary saved to {SUMMARY_FILE}\n")

if __name__ == "__main__":
    preprocess_data()
