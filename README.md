# Smart Fire Prediction System for Precision Agriculture

Official replication and implementation of the IEEE Sensors Journal paper:
> **Title**: MLSFDD: Machine-Learning-Based Smart Fire Prediction System for Precision Agriculture  
> **Authors**: Tapan Maity, Adi Nath Bhawani, Jagannath Samanta, Prabir Saha, Shubhankar Majumdar, Gautam Srivastava  
> **Journal**: *IEEE Sensors Journal*, Vol. 25, No. 5, March 1, 2025  
> **DOI**: [10.1109/JSEN.2025.3525546](https://doi.org/10.1109/JSEN.2025.3525546)

---

## 🌾 Project Overview

This project implements an IoT and Machine Learning-based fire prediction device designed specifically for agricultural crop fields. It uses 4 environmental parameters to predict crop fire risks before catastrophic spread:
1. **Flame Sensor**: Digital/analog sensing of flame infrared emissions.
2. **Smoke Sensor (MQ-2)**: Smoke concentration in PPM.
3. **Temperature Sensor (DHT11)**: Ambient crop canopy temperature in °C.
4. **Light-Dependent Resistor (LDR)**: Photoresistor sensing ambient light and combustion glow.

---

## 📊 Paper Reproducibility Mapping

| Paper Item | Code / Asset Location | Description |
| :--- | :--- | :--- |
| **Table I** | `processed_data/table_1_sensor_statistics.csv` | Statistical summary: Min, Max, Mean, SD, and CV% |
| **Table II** | `model_outputs/table_2_performance_analysis.csv` | Precision, Recall, Accuracy, F1 for Fire and No Fire |
| **Table III** | `model_outputs/table_3_error_comparison.csv` | MAE, MSE, RMSE, R², and RPD across DT, RF, KNN, SVR |
| **Algorithm 1** | `algorithm1_simulation.py` | Embedded threshold checking + ML decision |
| **Figure 4** | `app.py` (Web Dashboard) | Blynk Android application interface with circular gauges |
| **Figure 5** | `eda_outputs/figure_5_correlation_heatmap.png` | Pearson correlation heatmap |
| **Figure 6** | `evaluation_outputs/figure_6_performance_comparison.png` | Clustered bar chart of classification scores |
| **Figure 7** | `evaluation_outputs/figure_7_error_comparison.png` | Model error and RPD comparison chart |
| **Hardware** | `arduino/mlsfdd_nodemcu.ino` | NodeMCU (ESP8266) sketch with Blynk Cloud integration |

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess Data & Generate Table I
```bash
python preprocess.py
```

### 3. Generate Exploratory Visualizations & Figure 5 Heatmap
```bash
python eda.py
```

### 4. Train 4 ML Models (DT, RF, KNN, SVR) & Generate Tables II & III
```bash
python train_model.py
```
*Note: Decision Tree (DT) is exported as `models/best_model.pkl` as it achieved the highest accuracy (94%) and RPD (1.550) in the paper.*

### 5. Generate Evaluation Figures 6 & 7
```bash
python evaluate_model.py
```

### 6. Launch the Web Dashboard (Blynk Android App Theme)
Launch the app:
```powershell
python app.py
```
On first launch, the app creates a local `.env` with a random administrator password and prints the credentials once. Save the password; later launches reuse this configuration and do not prompt for credentials. The `.env` file is excluded from Git. For deployment over HTTPS, set `$env:SESSION_COOKIE_SECURE = "true"` before launching. Set `$env:DEVICE_API_TOKEN` only if external IoT devices need API access.

Open your browser at: **`http://127.0.0.1:5000`**

---

## 📡 REST API for IoT Devices

You can send sensor readings directly from NodeMCU / ESP8266 or Python scripts:

* **Endpoint**: `POST /api/predict`
* Dashboard API requests require an authenticated session. For an IoT device, set `DEVICE_API_TOKEN` on the server and send that token as the `X-API-Key` request header.
* **JSON Payload**:
  ```json
  {
    "flame": 1,
    "smoke": 16.5,
    "temperature": 41.2,
    "light": 1
  }
  ```
* **Sample Response**:
  ```json
  {
    "status": "FIRE ALERT",
    "decision_tree_prediction": "Fire",
    "algorithm1_rule_triggered": true,
    "timestamp": "2026-11-21 14:10:00"
  }
  ```

---

## 🌐 Multilingual Support (English, Tamil & Hindi)

The dashboard and interactive AI Chatbot feature complete native multilingual support:
* **English (Default)**: Full terminology aligned with IEEE Sensors Journal (2025).
* **தமிழ் (Tamil)**: Native vocabulary for South Indian agricultural and farmer communities (`ஸ்மார்ட் தீ கண்காணிப்பு அமைப்பு`, `விவசாயிகளுக்கான தீ தடுப்பு ஆலோசனைகள்`).
* **हिंदी (Hindi)**: Tailored for North and Central Indian farming sectors (`स्मार्ट अग्नि निगरानी प्रणाली`, `किसानों के लिए आग रोकथाम सलाह`).

Switch languages seamlessly via the top navigation dropdown or type directly into the AI Chatbot in Tamil/Hindi scripts!
