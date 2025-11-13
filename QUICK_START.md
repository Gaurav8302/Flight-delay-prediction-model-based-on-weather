# Flight Weather Delay Model - Quick Start Guide

**⚡ Get started in 5 minutes!**

---

## 📦 Dataset Information

**Source:** [Historical Flight and Weather Data (Kaggle)](https://www.kaggle.com/datasets/ioanagheorghiu/historical-flight-and-weather-data)

- **Time Period:** May - December 2019
- **Total Flights:** 5,512,903 flights
- **Coverage:** US domestic flights, nationwide airports

**Repository Includes:** `balanced_training_data.csv` (pre-processed, ready to use)  
**Not Included:** Raw CSV files (download from Kaggle if needed)

---

## 🎯 What This Model Does

Predicts flight weather delays based on origin airport weather conditions.

**Input:** 6 weather measurements + month  
**Output:** Delay category (0-4)  
**Accuracy:** 88.56% ✅

---

## 📦 Installation

```bash
pip install scikit-learn pandas numpy joblib
```

---

## 🏃 Training Options

### Option A: Quick Training (Recommended)
Use pre-processed data for faster training:

```powershell
python train_model_from_balanced_data.py
```
- ⏱️ Training time: ~1-2 hours
- 📊 Uses: `balanced_training_data.csv` (included)
- 📦 Outputs: `weather_delay_rf_model.pkl`

### Option B: Full Pipeline
Train from raw data with full preprocessing:

```powershell
python train_weather_delay_rf.py
```
- ⏱️ Training time: ~4 hours
- 📊 Uses: Raw CSVs in `5m data/` folder
- 📦 Outputs: Model + balanced dataset

---

## 🚀 Basic Usage

### 1. Load the Model

```python
import joblib
import pandas as pd

model = joblib.load('weather_delay_rf_cpu_from_cleaned.pkl')
```

### 2. Prepare Input Data

```python
weather = pd.DataFrame({
    'HourlyDryBulbTemperature_x': [45.0],    # Temperature (°F)
    'HourlyPrecipitation_x': [0.25],          # Precipitation (inches)
    'HourlyStationPressure_x': [29.85],       # Pressure (inHg)
    'HourlyVisibility_x': [3.0],              # Visibility (miles)
    'HourlyWindSpeed_x': [25],                # Wind speed (mph)
    'month': [11]                             # Month (1-12)
})
```

### 3. Make Prediction

```python
prediction = model.predict(weather)[0]

categories = {
    0: 'On-time (0 min)',
    1: 'Minor (1-30 min)',
    2: 'Moderate (31-60 min)',
    3: 'Major (61-120 min)',
    4: 'Severe (>120 min)'
}

print(f"Predicted delay: {categories[prediction]}")
```

### 4. Get Confidence (Optional)

```python
probabilities = model.predict_proba(weather)[0]
confidence = probabilities.max()

print(f"Confidence: {confidence:.1%}")
```

---

## 📋 Input Parameters

| Parameter | Unit | Example |
|-----------|------|---------|
| HourlyDryBulbTemperature_x | °F | 45.0 |
| HourlyPrecipitation_x | inches | 0.25 |
| HourlyStationPressure_x | inHg | 29.85 |
| HourlyVisibility_x | miles | 3.0 |
| HourlyWindSpeed_x | mph | 25 |
| month | 1-12 | 11 |

---

## 📤 Output Categories

| Value | Category | Delay |
|-------|----------|-------|
| 0 | On-time | 0 min |
| 1 | Minor | 1-30 min |
| 2 | Moderate | 31-60 min |
| 3 | Major | 61-120 min |
| 4 | Severe | >120 min |

---

## 💡 Complete Example

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('weather_delay_rf_cpu_from_cleaned.pkl')

# Example: Snowy winter day
weather = pd.DataFrame({
    'HourlyDryBulbTemperature_x': [28.0],   # Cold
    'HourlyPrecipitation_x': [0.8],         # Heavy snow
    'HourlyStationPressure_x': [29.4],      # Low pressure
    'HourlyVisibility_x': [1.5],            # Poor visibility
    'HourlyWindSpeed_x': [35],              # Strong winds
    'month': [1]                            # January
})

# Predict
prediction = model.predict(weather)[0]
probabilities = model.predict_proba(weather)[0]

# Display results
categories = ['On-time', 'Minor', 'Moderate', 'Major', 'Severe']
print(f"Prediction: {categories[prediction]} delay")
print(f"Confidence: {probabilities[prediction]:.1%}")
print(f"\nAll probabilities:")
for i, cat in enumerate(categories):
    print(f"  {cat}: {probabilities[i]:.1%}")
```

**Expected Output:**
```
Prediction: Major delay
Confidence: 72.3%

All probabilities:
  On-time: 3.2%
  Minor: 8.4%
  Moderate: 12.1%
  Major: 72.3%
  Severe: 4.0%
```

---

## 📚 More Information

- **Full Usage Guide:** See `MODEL_USAGE_GUIDE.md`
- **Technical Details:** See `TRAINING_DOCUMENTATION.md`
- **Deployment Guide:** See `DELIVERY_SUMMARY.md`

---

## ⚠️ Important Notes

1. **Use origin airport weather** (not destination)
2. **Ensure correct units** (°F, inches, inHg, miles, mph)
3. **Month must be 1-12** (not 0-11)
4. **Handle missing values** with 0 or median

---

## 🎯 Performance

- **Overall Accuracy:** 88.56%
- **Best Category:** Moderate delays (93.1%)
- **All Categories:** Above 83% accuracy
- **Training Time:** 4 hours
- **Prediction Time:** <1ms per flight

---

**Ready to use! 🚀**

*Last Updated: November 9, 2025*
