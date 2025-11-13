"""
Save-clean-then-train script (CPU)
1) Load files, keep only exact columns requested.
2) Produce cleaned CSV: training_data_cleaned.csv
   Columns: delay_weather,
            HourlyDryBulbTemperature_x, HourlyPrecipitation_x,
            HourlyStationPressure_x, HourlyVisibility_x, HourlyWindSpeed_x,
            month, weather_delay_category
3) Pause for inspection.
4) If you continue, train RandomForest on that CSV (features: weather cols + month).
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from imblearn.over_sampling import SMOTE

# -------- CONFIG --------
DATA_DIR = Path("5m data")
CSV_GLOB = "*.csv"
RANDOM_SEED = 42
N_ESTIMATORS = 3000  # Increased to 3000 for better accuracy
MAX_DEPTH = None  # No limit - let trees grow fully for maximum accuracy
MIN_SAMPLES_SPLIT = 2  # More aggressive - allow more splits
MIN_SAMPLES_LEAF = 1  # More aggressive - allow finer granularity
SMOTE_K = 3
CLEANED_CSV = Path("training_data_cleaned.csv")
BALANCED_TRAINING_CSV = Path("balanced_training_data.csv")  # Save balanced dataset

REQUIRED_COLS = [
    "carrier_code","flight_number","origin_airport","destination_airport","date",
    "scheduled_elapsed_time","tail_number","departure_delay","arrival_delay",
    "delay_carrier","delay_weather","delay_national_aviation_system","delay_security",
    "delay_late_aircarft_arrival","cancelled_code","year","month","day","weekday",
    "scheduled_departure_dt","scheduled_arrival_dt","actual_departure_dt","actual_arrival_dt",
    "STATION_x","HourlyDryBulbTemperature_x","HourlyPrecipitation_x","HourlyStationPressure_x",
    "HourlyVisibility_x","HourlyWindSpeed_x","STATION_y","HourlyDryBulbTemperature_y",
    "HourlyPrecipitation_y","HourlyStationPressure_y","HourlyVisibility_y","HourlyWindSpeed_y"
]

# Weather-only columns to keep
WEATHER_KEEP = [
    "delay_weather",
    "HourlyDryBulbTemperature_x",
    "HourlyPrecipitation_x",
    "HourlyStationPressure_x",
    "HourlyVisibility_x",
    "HourlyWindSpeed_x",
    "month"  # month of year (1-12)
]

# -------- HELPERS --------
def categorize_delay(x):
    """
    Categorize weather delays into 5 classes:
    0: On-time/No Weather Delay (0 min)
    1: Minor delay (1–30 min)
    2: Moderate delay (31–60 min)
    3: Major delay (61–120 min)
    4: Severe delay (>120 min)
    """
    try:
        x = float(x)
    except Exception:
        x = 0.0
    if x == 0:
        return 0
    elif x <= 30:
        return 1
    elif x <= 60:
        return 2
    elif x <= 120:
        return 3
    else:
        return 4

# -------- 1) LOAD minimal columns present across files --------
csv_files = sorted(DATA_DIR.glob(CSV_GLOB))
if not csv_files:
    raise FileNotFoundError(f"No CSV files in {DATA_DIR}")

parts = []
for f in csv_files:
    header = pd.read_csv(f, nrows=0).columns.str.strip().tolist()
    # decide which of WEATHER_KEEP are in this file
    to_read = [c for c in WEATHER_KEEP if c in header]
    # If month not present but 'date' present, we will derive month later
    if "month" not in to_read and "date" in header:
        to_read.append("date")
    if not to_read:
        continue
    df = pd.read_csv(f, usecols=to_read, low_memory=False)
    df.columns = df.columns.str.strip()
    parts.append(df)
    print(f"Loaded {f.name}: rows={len(df):,} cols={len(to_read)}")

if not parts:
    raise RuntimeError("No files contained required weather columns or date.")

full = pd.concat(parts, ignore_index=True)
print(f"Total rows loaded: {len(full):,}")

# -------- 2) CLEAN & CREATE month + select precise columns --------
# Ensure numeric
if "delay_weather" not in full.columns:
    # If not present in loaded chunk, try scanning original files for it (defensive)
    # But normally we loaded it above.
    raise ValueError("delay_weather column missing from loaded data")

full["delay_weather"] = pd.to_numeric(full["delay_weather"], errors="coerce").fillna(0).clip(lower=0)

# derive month if not present
if "month" not in full.columns:
    if "date" in full.columns:
        # parse date, extract month
        full["month"] = pd.to_datetime(full["date"], errors="coerce").dt.month.fillna(0).astype(int)
        # drop date after deriving month
        full.drop(columns=["date"], inplace=True)
    else:
        # fallback: set month 0
        full["month"] = 0

# Ensure weather numeric columns exist; if missing, fill with 0
for col in ["HourlyDryBulbTemperature_x","HourlyPrecipitation_x","HourlyStationPressure_x",
            "HourlyVisibility_x","HourlyWindSpeed_x"]:
    if col not in full.columns:
        print(f"Warning: {col} not found. Creating column filled with 0.")
        full[col] = 0
    else:
        full[col] = pd.to_numeric(full[col], errors="coerce").fillna(0)

# create category
full["weather_delay_category"] = full["delay_weather"].apply(categorize_delay).astype(int)

# final cleaned frame
clean_cols = [
    "delay_weather",
    "HourlyDryBulbTemperature_x","HourlyPrecipitation_x","HourlyStationPressure_x",
    "HourlyVisibility_x","HourlyWindSpeed_x",
    "month","weather_delay_category"
]
clean_df = full[clean_cols].copy()

# save CSV for inspection
clean_df.to_csv(CLEANED_CSV, index=False)
print(f"Cleaned CSV saved to: {CLEANED_CSV} ({len(clean_df):,} rows, {len(clean_df.columns)} cols)")

# Pause so user can inspect file and interrupt if needed
print("Inspect 'training_data_cleaned.csv' now. If you want to stop, terminate the script before pressing Enter.")
input("Press Enter to continue to training (or terminate the process to stop)...")

# -------- 3) PREPARE FOR TRAINING --------
# Strategy: 50/50 balance + boost underperforming categories through duplication
weather_rows = clean_df[clean_df["delay_weather"] > 0].copy()
no_delay_rows = clean_df[clean_df["delay_weather"] == 0].copy()

print(f"\nDataset split:")
print(f"  Weather delay > 0: {len(weather_rows):,}")
print(f"  No weather delay: {len(no_delay_rows):,}")

# Sample equal number of on-time flights
sample_size = len(weather_rows)
if len(no_delay_rows) > sample_size:
    no_delay_sample = no_delay_rows.sample(sample_size, random_state=RANDOM_SEED)
else:
    no_delay_sample = no_delay_rows.copy()

print(f"  No-delay sample: {len(no_delay_sample):,} (equal to delayed flights)")

# Separate delay categories
print(f"\nSynthetic gap-filling + duplication strategy...")
cat_0 = no_delay_sample.copy()  # On-time
cat_1 = weather_rows[weather_rows["weather_delay_category"] == 1].copy()  # Minor
cat_2 = weather_rows[weather_rows["weather_delay_category"] == 2].copy()  # Moderate
cat_3 = weather_rows[weather_rows["weather_delay_category"] == 3].copy()  # Major
cat_4 = weather_rows[weather_rows["weather_delay_category"] == 4].copy()  # Severe

print(f"  Original counts:")
print(f"    On-time: {len(cat_0):,}")
print(f"    Minor: {len(cat_1):,}")
print(f"    Moderate: {len(cat_2):,}")
print(f"    Major: {len(cat_3):,}")
print(f"    Severe: {len(cat_4):,}")

# Feature columns
feature_cols = ["HourlyDryBulbTemperature_x","HourlyPrecipitation_x","HourlyStationPressure_x",
                "HourlyVisibility_x","HourlyWindSpeed_x","month"]

# Step 1: Use SMOTE to synthetically fill gaps in Moderate and Major categories
print(f"\nStep 1: Filling feature space gaps with synthetic samples using SMOTE...")

# For Moderate (category 2): Create a temporary dataset with just Moderate + a few from another category
if len(cat_2) >= 5:  # Need at least 5 samples for SMOTE
    # Mix with some on-time samples so SMOTE has multiple classes
    temp_df = pd.concat([cat_2.head(min(len(cat_2), 1000)), cat_0.head(100)], ignore_index=True)
    X_temp = temp_df[feature_cols].astype(float).fillna(0)
    y_temp = temp_df["weather_delay_category"].astype(int)
    
    # Calculate how many synthetic samples we need (2x more than original for 3x total)
    target_moderate = len(cat_2) * 3
    smote_cat2 = SMOTE(sampling_strategy={2: target_moderate}, k_neighbors=min(3, len(cat_2)-1), random_state=42)
    X_resampled, y_resampled = smote_cat2.fit_resample(X_temp, y_temp)
    
    # Extract only the Moderate category samples
    cat_2_synthetic = pd.DataFrame(X_resampled[y_resampled == 2], columns=feature_cols)
    cat_2_synthetic["weather_delay_category"] = 2
    print(f"    Moderate: {len(cat_2):,} → {len(cat_2_synthetic):,} (added {len(cat_2_synthetic) - len(cat_2):,} synthetic samples)")
else:
    cat_2_synthetic = cat_2.copy()
    print(f"    Moderate: {len(cat_2):,} (too few samples for SMOTE)")

# For Major (category 3): Create a temporary dataset with just Major + a few from another category
if len(cat_3) >= 5:  # Need at least 5 samples for SMOTE
    # Mix with some on-time samples so SMOTE has multiple classes
    temp_df = pd.concat([cat_3.head(min(len(cat_3), 1000)), cat_0.head(100)], ignore_index=True)
    X_temp = temp_df[feature_cols].astype(float).fillna(0)
    y_temp = temp_df["weather_delay_category"].astype(int)
    
    # Calculate how many synthetic samples we need (2x more than original for 3x total)
    target_major = len(cat_3) * 3
    smote_cat3 = SMOTE(sampling_strategy={3: target_major}, k_neighbors=min(3, len(cat_3)-1), random_state=42)
    X_resampled, y_resampled = smote_cat3.fit_resample(X_temp, y_temp)
    
    # Extract only the Major category samples
    cat_3_synthetic = pd.DataFrame(X_resampled[y_resampled == 3], columns=feature_cols)
    cat_3_synthetic["weather_delay_category"] = 3
    print(f"    Major: {len(cat_3):,} → {len(cat_3_synthetic):,} (added {len(cat_3_synthetic) - len(cat_3):,} synthetic samples)")
else:
    cat_3_synthetic = cat_3.copy()
    print(f"    Major: {len(cat_3):,} (too few samples for SMOTE)")

# Step 2: Now duplicate the synthetically-enhanced Moderate and Major categories
print(f"\nStep 2: Duplicating synthetically-enhanced categories...")
cat_1_boosted = pd.concat([cat_1] * 2, ignore_index=True)  # 2x Minor (no synthetic)
cat_2_boosted = pd.concat([cat_2_synthetic] * 4, ignore_index=True)  # 4x synthetic Moderate
cat_3_boosted = pd.concat([cat_3_synthetic] * 4, ignore_index=True)  # 4x synthetic Major
cat_4_boosted = pd.concat([cat_4] * 2, ignore_index=True)  # 2x Severe (no synthetic)

print(f"  After synthetic generation + duplication:")
print(f"    On-time: {len(cat_0):,} (no change)")
print(f"    Minor: {len(cat_1_boosted):,} (2x duplication)")
print(f"    Moderate: {len(cat_2_boosted):,} (3x synthetic → 4x duplication = 12x effective)")
print(f"    Major: {len(cat_3_boosted):,} (3x synthetic → 4x duplication = 12x effective)")
print(f"    Severe: {len(cat_4_boosted):,} (2x duplication)")

# Combine all categories
train_df = pd.concat([cat_0, cat_1_boosted, cat_2_boosted, cat_3_boosted, cat_4_boosted], ignore_index=True)
print(f"\nSynthetic + boosted training dataset: {len(train_df):,} rows")

# Save the balanced training dataset for inspection
train_df.to_csv(BALANCED_TRAINING_CSV, index=False)
print(f"✓ Balanced dataset saved to: {BALANCED_TRAINING_CSV}")

# Show category distribution before final SMOTE
print(f"\nCategory distribution in balanced dataset:")
cat_dist = train_df["weather_delay_category"].value_counts().sort_index()
category_names = {0: 'On-time', 1: 'Minor', 2: 'Moderate', 3: 'Major', 4: 'Severe'}
for cat, count in cat_dist.items():
    pct = (count / len(train_df)) * 100
    name = category_names.get(cat, f'Category {cat}')
    print(f"  {cat} - {name:12s}: {count:7,} ({pct:5.2f}%)")

# Features and target
X = train_df[feature_cols].astype(float).fillna(0)
y = train_df["weather_delay_category"].astype(int)

# Final SMOTE to balance all classes equally

print("\nApplying SMOTE to fully balance all classes...")
print("Class distribution before SMOTE:", y.value_counts().to_dict())

k_neighbors = min(SMOTE_K, max(1, int(y.value_counts().min() - 1)))
sm = SMOTE(random_state=RANDOM_SEED, k_neighbors=k_neighbors)
X_res, y_res = sm.fit_resample(X, y)

print("Class distribution after SMOTE:", pd.Series(y_res).value_counts().to_dict())
print(f"Total samples after SMOTE: {len(X_res):,}")

# Train/test split with stratification
print(f"\nSplitting into train (80%) and test (20%) sets with stratification...")
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, stratify=y_res, random_state=RANDOM_SEED
)
print(f"  Training samples: {len(X_train):,}")
print(f"  Test samples: {len(X_test):,}")
print(f"  Features: {len(feature_cols)}")

# -------- 4) TRAIN RandomForest (CPU) with optimized parameters --------
print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST CLASSIFIER")
print("=" * 80)
print(f"Model parameters:")
print(f"  n_estimators: {N_ESTIMATORS} trees")
print(f"  max_depth: {MAX_DEPTH}")
print(f"  min_samples_split: {MIN_SAMPLES_SPLIT}")
print(f"  min_samples_leaf: {MIN_SAMPLES_LEAF}")
print(f"  bootstrap: True")
print(f"  n_jobs: -1 (all CPU cores)")
print(f"  random_state: {RANDOM_SEED}")

rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    n_jobs=-1,
    random_state=RANDOM_SEED,
    verbose=1
)

start = datetime.now()
rf.fit(X_train, y_train)
train_time = (datetime.now() - start).total_seconds()
print(f"\n✓ Training completed in {train_time:.1f}s ({train_time/60:.2f} minutes)")

# -------- 5) EVALUATE & SAVE --------
print("\n" + "=" * 80)
print("MODEL EVALUATION")
print("=" * 80)

y_pred = rf.predict(X_test)
y_train_pred = rf.predict(X_train)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print(f"\nAccuracy Scores:")
print(f"  Train Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"  Test Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"  Overfitting gap: {(train_acc - test_acc)*100:.2f}%")
print(f"\nF1 Scores:")
print(f"  F1 (macro):    {f1_macro:.4f}")
print(f"  F1 (weighted): {f1_weighted:.4f}")

print("\nClassification report:\n", classification_report(y_test, y_pred, digits=3, target_names=['On-time','Minor','Moderate','Major','Severe']))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# Feature importances
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importances:")
for idx, row in feature_importance.iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.6f}")

# Save model and metadata
print("\n" + "=" * 80)
print("SAVING MODEL AND ARTIFACTS")
print("=" * 80)

joblib.dump(rf, "weather_delay_rf_cpu_from_cleaned.pkl")
joblib.dump(feature_cols, "model_features_from_cleaned.pkl")
meta = {
    "features": feature_cols,
    "n_features": len(feature_cols),
    "n_estimators": N_ESTIMATORS,
    "max_depth": MAX_DEPTH,
    "min_samples_split": MIN_SAMPLES_SPLIT,
    "min_samples_leaf": MIN_SAMPLES_LEAF,
    "training_seconds": train_time,
    "train_accuracy": train_acc,
    "test_accuracy": test_acc,
    "f1_macro": f1_macro,
    "f1_weighted": f1_weighted,
    "date": datetime.now().isoformat()
}
joblib.dump(meta, "model_metadata_from_cleaned.pkl")

print(f"✓ Model saved: weather_delay_rf_cpu_from_cleaned.pkl")
print(f"✓ Features saved: model_features_from_cleaned.pkl")
print(f"✓ Metadata saved: model_metadata_from_cleaned.pkl")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"Final Test Accuracy: {test_acc*100:.2f}%")
print(f"Model saved with {N_ESTIMATORS} trees, max_depth={MAX_DEPTH}")
print("=" * 80)
