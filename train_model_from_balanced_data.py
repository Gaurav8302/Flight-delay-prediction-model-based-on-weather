"""
Train Random Forest model using pre-processed balanced_training_data.csv
This script assumes data preprocessing is already done and simply trains the model.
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

# -------- CONFIG --------
BALANCED_DATA = Path("balanced_training_data.csv")
RANDOM_SEED = 42
N_ESTIMATORS = 3000  # Increased to 3000 for better accuracy
MAX_DEPTH = None  # No limit - let trees grow fully for maximum accuracy
MIN_SAMPLES_SPLIT = 2  # More aggressive - allow more splits
MIN_SAMPLES_LEAF = 1  # More aggressive - allow finer granularity

# Feature columns (weather data + month)
FEATURE_COLS = [
    "HourlyDryBulbTemperature_x",
    "HourlyPrecipitation_x",
    "HourlyStationPressure_x",
    "HourlyVisibility_x",
    "HourlyWindSpeed_x",
    "month"
]

# -------- 1) LOAD PRE-PROCESSED DATA --------
print("=" * 80)
print("LOADING PRE-PROCESSED BALANCED TRAINING DATA")
print("=" * 80)

if not BALANCED_DATA.exists():
    raise FileNotFoundError(f"Pre-processed data not found: {BALANCED_DATA}\n"
                          f"Please run 'train_weather_delay_rf.py' first to generate the balanced dataset.")

df = pd.read_csv(BALANCED_DATA)
print(f"✓ Loaded {len(df):,} samples from {BALANCED_DATA}")
print(f"✓ Columns: {list(df.columns)}")

# Verify required columns exist
missing_cols = [col for col in FEATURE_COLS + ["weather_delay_category"] if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# -------- 2) PREPARE DATA --------
print("\n" + "=" * 80)
print("DATA PREPARATION")
print("=" * 80)

# Features and target
X = df[FEATURE_COLS].astype(float).fillna(0)
y = df["weather_delay_category"].astype(int)

print(f"\nDataset shape:")
print(f"  Features (X): {X.shape}")
print(f"  Target (y): {y.shape}")

print(f"\nCategory distribution:")
cat_dist = y.value_counts().sort_index()
category_names = {0: 'On-time', 1: 'Minor', 2: 'Moderate', 3: 'Major', 4: 'Severe'}
for cat, count in cat_dist.items():
    pct = (count / len(y)) * 100
    name = category_names.get(cat, f'Category {cat}')
    print(f"  {cat} - {name:12s}: {count:7,} ({pct:5.2f}%)")

# Train/test split with stratification
print(f"\nSplitting into train (80%) and test (20%) sets with stratification...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
)
print(f"  Training samples: {len(X_train):,}")
print(f"  Test samples: {len(X_test):,}")
print(f"  Features: {len(FEATURE_COLS)}")

# -------- 3) TRAIN RandomForest (CPU) --------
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
print("\nTraining started...")
rf.fit(X_train, y_train)
train_time = (datetime.now() - start).total_seconds()
print(f"\n✓ Training completed in {train_time:.1f}s ({train_time/60:.2f} minutes)")

# -------- 4) EVALUATE --------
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

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3, target_names=['On-time','Minor','Moderate','Major','Severe']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importances
feature_importance = pd.DataFrame({
    'feature': FEATURE_COLS,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importances:")
for idx, row in feature_importance.iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.6f}")

# -------- 5) SAVE MODEL --------
print("\n" + "=" * 80)
print("SAVING MODEL AND ARTIFACTS")
print("=" * 80)

model_file = "weather_delay_rf_model.pkl"
features_file = "model_features.pkl"
metadata_file = "model_metadata.pkl"

joblib.dump(rf, model_file)
joblib.dump(FEATURE_COLS, features_file)

meta = {
    "features": FEATURE_COLS,
    "n_features": len(FEATURE_COLS),
    "n_estimators": N_ESTIMATORS,
    "max_depth": MAX_DEPTH,
    "min_samples_split": MIN_SAMPLES_SPLIT,
    "min_samples_leaf": MIN_SAMPLES_LEAF,
    "training_seconds": train_time,
    "train_accuracy": train_acc,
    "test_accuracy": test_acc,
    "f1_macro": f1_macro,
    "f1_weighted": f1_weighted,
    "date": datetime.now().isoformat(),
    "training_data": str(BALANCED_DATA)
}
joblib.dump(meta, metadata_file)

print(f"✓ Model saved: {model_file}")
print(f"✓ Features saved: {features_file}")
print(f"✓ Metadata saved: {metadata_file}")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"Final Test Accuracy: {test_acc*100:.2f}%")
print(f"Model saved with {N_ESTIMATORS} trees, max_depth={MAX_DEPTH}")
print("=" * 80)
