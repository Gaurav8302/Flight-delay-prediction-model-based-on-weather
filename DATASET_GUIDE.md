# Dataset and Training Guide

## 📊 Dataset Information

### Source
**Historical Flight and Weather Data**  
- **Platform:** Kaggle
- **URL:** https://www.kaggle.com/datasets/ioanagheorghiu/historical-flight-and-weather-data
- **Size:** ~3GB (8 CSV files)
- **Period:** May 2019 - December 2019
- **Total Flights:** 5,512,903

### Files Available
```
05-2019.csv  (~375 MB)
06-2019.csv  (~375 MB)
07-2019.csv  (~375 MB)
08-2019.csv  (~375 MB)
09-2019.csv  (~375 MB)
10-2019.csv  (~375 MB)
11-2019.csv  (~375 MB)
12-2019.csv  (~375 MB)
```

---

## 🚀 Complete Setup Guide

### Option 1: Quick Start (Recommended for Beginners)

Use this if you just want to train a model quickly without downloading large datasets.

**What You Need:**
- ✅ This GitHub repository (already contains `balanced_training_data.csv`)
- ✅ Python 3.8+
- ✅ 8GB+ RAM

**Steps:**

1. **Clone the repository:**
   ```powershell
   git clone <your-repo-url>
   cd "Flight DELAY RF MODEL"
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Train the model:**
   ```powershell
   python train_model_from_balanced_data.py
   ```

4. **Wait for training:** ~1-2 hours

5. **Files generated:**
   - `weather_delay_rf_model.pkl` (trained model)
   - `model_features.pkl` (feature names)
   - `model_metadata.pkl` (training metadata)

6. **Make predictions:** See `MODEL_USAGE_GUIDE.md`

---

### Option 2: Full Pipeline (Advanced Users)

Use this if you want to work with raw data, modify preprocessing, or understand the complete pipeline.

**What You Need:**
- ✅ This GitHub repository
- ✅ Raw Kaggle dataset (download separately)
- ✅ Python 3.8+
- ✅ 16GB+ RAM (recommended)
- ✅ 5GB+ free disk space

**Steps:**

1. **Clone the repository:**
   ```powershell
   git clone <your-repo-url>
   cd "Flight DELAY RF MODEL"
   ```

2. **Download Kaggle dataset:**
   - Visit: https://www.kaggle.com/datasets/ioanagheorghiu/historical-flight-and-weather-data
   - Click "Download" (requires Kaggle account)
   - Download all 8 CSV files (05-2019.csv through 12-2019.csv)

3. **Create data folder:**
   ```powershell
   mkdir "5m data"
   ```

4. **Move CSV files:**
   - Place all 8 downloaded CSV files into the `5m data/` folder
   - Your structure should look like:
     ```
     Flight DELAY RF MODEL/
     ├── 5m data/
     │   ├── 05-2019.csv
     │   ├── 06-2019.csv
     │   ├── 07-2019.csv
     │   ├── 08-2019.csv
     │   ├── 09-2019.csv
     │   ├── 10-2019.csv
     │   ├── 11-2019.csv
     │   └── 12-2019.csv
     ├── train_weather_delay_rf.py
     └── ...
     ```

5. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

6. **Run full pipeline:**
   ```powershell
   python train_weather_delay_rf.py
   ```

7. **Wait for training:** ~4 hours

8. **Files generated:**
   - `training_data_cleaned.csv` (cleaned raw data)
   - `balanced_training_data.csv` (balanced dataset for reuse)
   - `weather_delay_rf_cpu_from_cleaned.pkl` (trained model)
   - `model_features_from_cleaned.pkl` (feature names)
   - `model_metadata_from_cleaned.pkl` (training metadata)

9. **Reuse balanced dataset:**
   - For faster retraining, use `train_model_from_balanced_data.py`
   - No need to download Kaggle data again

---

## 🗂️ Which Files Go Where?

### Included in GitHub Repository
✅ `balanced_training_data.csv` - Pre-processed balanced dataset  
✅ `train_model_from_balanced_data.py` - Quick training script  
✅ `train_weather_delay_rf.py` - Full pipeline script  
✅ All documentation files  
✅ `requirements.txt`

### NOT Included (You Generate or Download)
❌ `5m data/` folder - Download from Kaggle  
❌ `*.pkl` files (models) - Too large for GitHub (generated locally)  
❌ `training_data_cleaned.csv` - Intermediate file (generated if using full pipeline)

---

## 📋 Decision Tree: Which Script Should I Use?

```
START
  │
  ├─ Do you have raw Kaggle CSV files?
  │   │
  │   ├─ YES ──> Do you want to modify preprocessing?
  │   │          │
  │   │          ├─ YES ──> Use: train_weather_delay_rf.py
  │   │          │          Time: ~4 hours
  │   │          │
  │   │          └─ NO ───> Use: train_model_from_balanced_data.py
  │   │                     Time: ~1-2 hours
  │   │
  │   └─ NO ───> Do you have balanced_training_data.csv?
  │              │
  │              ├─ YES ──> Use: train_model_from_balanced_data.py
  │              │          Time: ~1-2 hours
  │              │
  │              └─ NO ───> Download from Kaggle first
  │                         Then use: train_weather_delay_rf.py
```

---

## 🎯 Quick Reference Table

| Scenario | Script | Training Time | Input Required |
|----------|--------|---------------|----------------|
| **First-time user (no data)** | `train_model_from_balanced_data.py` | 1-2 hours | None (uses included CSV) |
| **Have Kaggle CSVs** | `train_weather_delay_rf.py` | 4 hours | 8 CSV files in `5m data/` |
| **Retraining model** | `train_model_from_balanced_data.py` | 1-2 hours | `balanced_training_data.csv` |
| **Experimenting with parameters** | `train_model_from_balanced_data.py` | 1-2 hours | `balanced_training_data.csv` |
| **Modifying preprocessing** | `train_weather_delay_rf.py` | 4 hours | 8 CSV files in `5m data/` |

---

## 💾 Storage Requirements

| Component | Size | Location |
|-----------|------|----------|
| GitHub repository (clone) | ~15 MB | Your computer |
| `balanced_training_data.csv` | ~12 MB | Included in repo |
| Raw Kaggle dataset | ~3 GB | Download separately |
| Trained model (`.pkl` files) | ~500 MB | Generated locally |
| `training_data_cleaned.csv` | ~373 MB | Generated if using full pipeline |

**Total (Quick Start):** ~15 MB + 500 MB = ~515 MB  
**Total (Full Pipeline):** ~15 MB + 3 GB + 500 MB + 373 MB = ~3.9 GB

---

## 🔧 System Requirements

### Minimum Requirements
- **CPU:** 4 cores
- **RAM:** 8 GB
- **Storage:** 1 GB free space (Quick Start) or 5 GB (Full Pipeline)
- **Python:** 3.8 or higher
- **OS:** Windows, macOS, or Linux

### Recommended Requirements
- **CPU:** 8+ cores (faster training)
- **RAM:** 16 GB (smoother experience)
- **Storage:** 10 GB free space
- **Python:** 3.9 or 3.10
- **OS:** Windows 10/11, macOS 11+, Ubuntu 20.04+

---

## 🐛 Troubleshooting

### "No such file or directory: balanced_training_data.csv"
**Solution:** Make sure you've cloned the repository. The file should be in the root folder.

### "No CSV files in 5m data/"
**Solution:** 
1. Download dataset from Kaggle
2. Create `5m data` folder
3. Place all 8 CSV files inside

### "Out of memory"
**Solution:** 
- Close other applications
- Use Quick Start script (less memory intensive)
- Reduce `n_estimators` in script (e.g., 1000 instead of 3000)

### "Training taking too long"
**Expected times:**
- Quick Start: 1-2 hours (normal)
- Full Pipeline: 4 hours (normal)

**To speed up:**
- Use Quick Start script
- Reduce `n_estimators` to 1000
- Use fewer CPU cores might actually help if system is overheating

---

## 📚 Next Steps

After training:
1. **Load model:** See `MODEL_USAGE_GUIDE.md`
2. **Make predictions:** See `QUICK_START.md`
3. **Understand training:** See `TRAINING_DOCUMENTATION.md`
4. **Deploy model:** See `DELIVERY_SUMMARY.md`

---

## 🆘 Still Need Help?

Check these resources:
- **Quick Start:** `QUICK_START.md` - 5-minute guide
- **Usage Guide:** `MODEL_USAGE_GUIDE.md` - How to use the model
- **Training Details:** `TRAINING_DOCUMENTATION.md` - Technical specifications
- **Script Comparison:** `TRAINING_SCRIPTS.md` - Detailed script comparison

---

**Last Updated:** November 13, 2025
