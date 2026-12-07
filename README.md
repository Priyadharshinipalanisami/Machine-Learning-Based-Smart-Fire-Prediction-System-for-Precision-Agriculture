# MLSFDD – Machine Learning-Based Smart Fire Prediction System for Precision Agriculture

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-497749%20Records-success)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## 📌 Project Overview

The **Machine-Learning-Based Smart Fire Prediction System for Precision Agriculture (MLSFDD)** focuses on analysing environmental sensor data and identifying potential fire-alert conditions using machine learning techniques.

The project uses an existing environmental sensor dataset containing 497,749 records and 10 attributes. It includes data inspection, preprocessing, exploratory data analysis, machine learning model development and performance evaluation.

The system aims to support data-driven fire-risk assessment in agricultural environments.

---

## 🎯 Project Objectives

- Load and inspect the environmental sensor dataset.
- Analyse dataset structure and statistical information.
- Handle missing values, invalid readings and duplicate records.
- Perform data preprocessing and feature preparation.
- Conduct Exploratory Data Analysis (EDA).
- Implement and compare machine learning algorithms.
- Evaluate model performance using suitable metrics.
- Identify fire-alert categories from sensor data.

---

## 📊 Dataset Information

| Property | Details |
|---|---|
| Dataset Name | Environmental Sensor Dataset |
| Domain | Precision Agriculture and Fire Monitoring |
| Dataset Format | CSV |
| Total Records | 497,749 |
| Total Attributes | 10 |
| Target Variable | `fire_alert_status` |
| Number of Classes | 3 |
| Status | Preprocessed |

### Target Variable

| Class Value | Description |
|---|---|
| 0 | No Fire Alert |
| 1 | Pre-alert |
| 2 | Fire Alert |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Computing |
| Scikit-learn | Machine Learning |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Joblib | Model Saving and Loading |
| Flask / Streamlit | Application Development, where implemented |

---

## 🧠 Machine Learning Algorithms

The project compares the following algorithms:

1. **Decision Tree:** Uses tree-based decision rules to make predictions.
2. **Random Forest:** Combines multiple decision trees to improve prediction performance.
3. **K-Nearest Neighbours (KNN):** Predicts based on the nearest data points.
4. **Support Vector Regression (SVR):** Models continuous numerical values.

---

## 🔄 Project Methodology

The project follows these stages:

1. Dataset Loading
2. Data Inspection
3. Missing Value Analysis
4. Invalid Reading Detection
5. Duplicate Handling
6. Data Preprocessing
7. Exploratory Data Analysis
8. Training and Testing Data Preparation
9. Machine Learning Model Training
10. Model Performance Evaluation
11. Fire-Alert Prediction

---

## 📈 Performance Evaluation

The model comparison in the project report includes:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Ratio of Performance to Deviation (RPD)

The reported comparison shows different strengths across the models:

- Decision Tree achieved the lowest MAE.
- Random Forest achieved the lowest RMSE.
- KNN achieved the highest R² score.

*Note: These are regression-style evaluation results reported in the project reference. They should be distinguished from classification metrics such as accuracy, precision, recall and F1-score.*

---

## 💡 Project Impact

This project demonstrates how machine learning can analyse environmental sensor data to identify fire-related patterns and support early fire-risk assessment. It provides a foundation for developing intelligent environmental monitoring solutions for agricultural safety.

---

## 🚀 Future Improvements

- Integration of real-time IoT sensors.
- Automated fire-alert notifications.
- Continuous environmental monitoring.
- Improved prediction and model optimization.
- Enhanced web-based monitoring dashboard.

---

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Python programming.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Machine learning model development.
- Model comparison and evaluation.
- Environmental sensor data analysis.
- Predictive modelling.

---

## 🏁 Conclusion

The MLSFDD project demonstrates the application of machine learning techniques to environmental sensor data for fire-alert prediction. Through data preprocessing, exploratory analysis and model comparison, the project provides a foundation for data-driven fire-risk assessment in precision agriculture.

---

## 👩‍💻 Author

**Priyadharshini P**

MCA Student

**Areas of Interest:** Data Science | Machine Learning | Artificial Intelligence | Python
