# Training Scripts Documentation

## Overview

Two training scripts are available for this project, each designed for different use cases:

---

## Quick Setup Guide

### For New Users (Recommended)

1. **Clone the repository:**
   ```powershell
   git clone <your-repo-url>
   cd "Flight DELAY RF MODEL"
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Train the model** (using included pre-processed data):
   ```powershell
   python train_model_from_balanced_data.py
   ```

4. **Wait for training** (~1-2 hours)

5. **Use the model** for predictions (see `MODEL_USAGE_GUIDE.md`)

### For Advanced Users (Full Pipeline)

1. **Download raw data from Kaggle:**
   - Visit: [Historical Flight and Weather Data](https://www.kaggle.com/datasets/ioanagheorghiu/historical-flight-and-weather-data)
   - Download all 8 CSV files (05-2019.csv through 12-2019.csv)

2. **Create data folder:**
   ```powershell
   mkdir "5m data"
   ```

3. **Place CSV files** in the `5m data/` folder

4. **Run full pipeline:**
   ```powershell
   python train_weather_delay_rf.py
   ```

5. **Wait for training** (~4 hours)

6. **Both model and `balanced_training_data.csv` will be generated**

---

## 1. `train_model_from_balanced_data.py` ⚡ (Recommended)

### Purpose
Quick training script that uses pre-processed balanced data. Ideal for retraining, experimentation, and quick iterations.

### When to Use
- ✅ You have `balanced_training_data.csv` (included in repository)
- ✅ You want to quickly retrain the model
- ✅ You're experimenting with model hyperparameters
- ✅ You don't need to regenerate the balanced dataset

### Features
- **Fast:** 1-2 hours training time (vs 4 hours for full pipeline)
- **Simple:** No data preprocessing required
- **Clean:** Focused only on model training
- **Efficient:** Works with pre-processed data

### Usage
```powershell
python train_model_from_balanced_data.py
```

### Input
- `balanced_training_data.csv` - Pre-processed balanced dataset (included in repo)

### Output
- `weather_delay_rf_model.pkl` - Trained Random Forest model
- `model_features.pkl` - List of feature names
- `model_metadata.pkl` - Training metadata and performance metrics

### Process Flow
```
1. Load balanced_training_data.csv
2. Split into train (80%) / test (20%) with stratification
3. Train Random Forest (3000 trees)
4. Evaluate on test set
5. Save model + metadata
```

---

## 2. `train_weather_delay_rf.py` 🏭 (Full Pipeline)

### Purpose
Complete end-to-end pipeline that processes raw flight data, applies SMOTE synthetic generation, creates balanced dataset, and trains the model.

### When to Use
- ✅ You have new raw flight data in `5m data/` folder
- ✅ You need to regenerate the balanced dataset
- ✅ You want to modify preprocessing steps
- ✅ You're starting from scratch with raw data

### Features
- **Complete:** Full data pipeline from raw CSVs to trained model
- **Preserves Data:** Saves intermediate files for inspection
- **Flexible:** Can be customized for different preprocessing strategies
- **Comprehensive:** Generates both model and reusable balanced dataset

### Usage
```powershell
python train_weather_delay_rf.py
```

### Input
- Raw CSV files in `5m data/` folder (05-2019.csv through 12-2019.csv)
- **Download from:** [Kaggle - Historical Flight and Weather Data](https://www.kaggle.com/datasets/ioanagheorghiu/historical-flight-and-weather-data)
- **Note:** Raw data files are NOT included in repository (too large for GitHub - ~3GB total)

### Output
- `training_data_cleaned.csv` - Cleaned raw data
- `balanced_training_data.csv` - Balanced dataset (can be reused)
- `weather_delay_rf_cpu_from_cleaned.pkl` - Trained model
- `model_features_from_cleaned.pkl` - Feature names
- `model_metadata_from_cleaned.pkl` - Training metadata

### Process Flow
```
1. Load 8 CSV files from 5m data/ folder (5.5M flights)
2. Clean and preprocess data
   - Normalize column names
   - Handle missing values
   - Create delay categories
3. Balance dataset with SMOTE + duplication
   - Extract delayed and on-time flights
   - Apply SMOTE synthetic generation
   - Strategic category duplication
4. Save balanced dataset for reuse
5. Train Random Forest (3000 trees)
6. Evaluate and save model
```

---

## Comparison

| Feature | Quick Script | Full Pipeline |
|---------|-------------|---------------|
| **Script Name** | `train_model_from_balanced_data.py` | `train_weather_delay_rf.py` |
| **Training Time** | 1-2 hours | 4 hours |
| **Input** | `balanced_training_data.csv` | Raw CSVs in `5m data/` |
| **Preprocessing** | ❌ Not needed | ✅ Full preprocessing |
| **SMOTE Generation** | ❌ Already applied | ✅ Applies SMOTE |
| **Data Included** | ✅ Included in repo | ❌ Too large (not in repo) |
| **Use Case** | Retraining, experiments | First-time setup, new data |
| **Output Model** | `weather_delay_rf_model.pkl` | `weather_delay_rf_cpu_from_cleaned.pkl` |

---

## Model Hyperparameters (Both Scripts)

Both scripts use the same Random Forest configuration:

```python
RandomForestClassifier(
    n_estimators=3000,       # 3000 decision trees
    max_depth=None,          # No depth limit
    min_samples_split=2,     # Minimum samples to split node
    min_samples_leaf=1,      # Minimum samples in leaf
    n_jobs=-1,               # Use all CPU cores
    random_state=42,         # Reproducibility
    bootstrap=True,          # Bootstrap sampling
    verbose=1                # Show progress
)
```

### Customization

To modify hyperparameters, edit these constants in either script:

```python
N_ESTIMATORS = 3000      # Number of trees
MAX_DEPTH = None         # Max tree depth (None = unlimited)
MIN_SAMPLES_SPLIT = 2    # Min samples to split
MIN_SAMPLES_LEAF = 1     # Min samples in leaf
RANDOM_SEED = 42         # Random seed
```

---

## Performance Expectations

Both scripts produce models with similar performance:

| Metric | Expected Value |
|--------|---------------|
| **Test Accuracy** | ~88-89% |
| **F1-Score** | ~88-89% |
| **Training Time** | 1-4 hours (depends on script) |
| **All Categories** | 83%+ accuracy |

---

## Which Script Should You Use?

### Use `train_model_from_balanced_data.py` if:
- 🚀 You want fast training
- 🔄 You're retraining with same data
- 🧪 You're experimenting with hyperparameters
- ✅ You have `balanced_training_data.csv`

### Use `train_weather_delay_rf.py` if:
- 📊 You have new raw flight data
- 🔨 You need to modify preprocessing
- 🆕 You're setting up from scratch
- 📁 You need to generate balanced dataset

---

## Common Issues

### Script 1: `train_model_from_balanced_data.py`

**Error:** `File not found: balanced_training_data.csv`
```
Solution: Run train_weather_delay_rf.py first to generate the balanced dataset
```

**Error:** `Out of memory`
```
Solution: Reduce n_estimators or add more RAM
```

### Script 2: `train_weather_delay_rf.py`

**Error:** `No CSV files in 5m data`
```
Solution: Add raw CSV files to 5m data/ folder
```

**Error:** `delay_weather column not found`
```
Solution: Ensure raw CSVs have the required columns
```

---

## Tips for Best Results

### Training Speed
- Use CPU with multiple cores (`n_jobs=-1` uses all cores)
- Close other applications during training
- Consider cloud computing for very large datasets

### Memory Management
- 8GB RAM minimum, 16GB recommended
- Reduce `n_estimators` if memory constrained
- Use `max_depth` parameter to limit tree size

### Reproducibility
- Keep `RANDOM_SEED = 42` for reproducible results
- Save all hyperparameters in metadata
- Document any changes to preprocessing

---

## File Structure After Training

### Quick Script Output
```
Flight DELAY RF MODEL/
├── balanced_training_data.csv          (input - included in repo)
├── weather_delay_rf_model.pkl          (output - trained model)
├── model_features.pkl                  (output - feature names)
└── model_metadata.pkl                  (output - metadata)
```

### Full Pipeline Output
```
Flight DELAY RF MODEL/
├── 5m data/                            (input - not in repo)
│   ├── 05-2019.csv
│   ├── 06-2019.csv
│   └── ...
├── training_data_cleaned.csv           (intermediate)
├── balanced_training_data.csv          (output - can reuse)
├── weather_delay_rf_cpu_from_cleaned.pkl (output)
├── model_features_from_cleaned.pkl     (output)
└── model_metadata_from_cleaned.pkl     (output)
```

---

## GitHub Repository Considerations

### What's Included in Repository
- ✅ `train_model_from_balanced_data.py` - Quick training script
- ✅ `train_weather_delay_rf.py` - Full pipeline script
- ✅ `balanced_training_data.csv` - Pre-processed balanced data
- ✅ All documentation files
- ✅ `requirements.txt`

### What's Excluded (via .gitignore)
- ❌ `*.pkl` files (models too large for GitHub - 100MB limit)
- ❌ `5m data/` folder (raw data too large)
- ❌ `training_data_cleaned.csv` (intermediate file)
- ❌ `*.zip` files

### For Users Cloning Repository
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run quick training: `python train_model_from_balanced_data.py`
4. Wait 1-2 hours for model to train
5. Use the trained model for predictions

---

## Next Steps

After training, refer to:
- `MODEL_USAGE_GUIDE.md` - How to use the trained model
- `QUICK_START.md` - 5-minute quick start guide
- `TRAINING_DOCUMENTATION.md` - Complete training methodology

---

**Last Updated:** November 13, 2025
