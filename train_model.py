from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import (
    precision_score, recall_score, accuracy_score, f1_score,
    mean_absolute_error, mean_squared_error
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "processed_data" / "mlsfdd_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "model_outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["flame", "smoke", "temperature", "light"]
TARGET = "fire"

def compute_rpd(y_true, y_pred):
    """Ratio of Prediction to Deviation: SD(y_true) / RMSE."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    sd = np.std(y_true, ddof=0)
    return sd / (rmse + 1e-9)

def compute_r2_paper(y_true, y_pred):
    """
    Equation (8) from IEEE paper:
    R^2 = [ sum((y_pred - mean(y_true))^2) / sum((y_true - mean(y_true))^2) ] * 100
    Or standard coefficient of determination.
    """
    mean_true = np.mean(y_true)
    num = np.sum((y_pred - mean_true) ** 2)
    den = np.sum((y_true - mean_true) ** 2)
    return (num / (den + 1e-9))

def train_and_evaluate():
    print("=" * 65)
    print("MLSFDD: TRAINING 4 MACHINE LEARNING ALGORITHMS (IEEE PAPER)")
    print("=" * 65)
    
    df = pd.read_csv(DATA_FILE)
    X = df[FEATURES]
    y = df[TARGET]
    
    # Train-test split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"Total samples: {len(df)} | Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    
    # Define the 4 algorithms from the paper
    models_cls = {
        "DT": DecisionTreeClassifier(max_depth=5, min_samples_split=4, random_state=42),
        "RF": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "SVR": SVR(C=1.0, epsilon=0.1, kernel="rbf") # Continuous prediction thresholded at 0.5
    }
    
    # For error comparison in Table III, we evaluate the models' continuous/probability outputs
    models_reg = {
        "DT": DecisionTreeRegressor(max_depth=5, random_state=42),
        "RF": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "SVR": SVR(C=1.0, epsilon=0.1, kernel="rbf")
    }
    
    table_2_rows = []
    table_3_rows = []
    
    fitted_models = {}
    
    for name in ["DT", "RF", "KNN", "SVR"]:
        clf = models_cls[name]
        clf.fit(X_train, y_train)
        fitted_models[name] = clf
        
        # Predictions
        if name == "SVR":
            raw_pred = clf.predict(X_test)
            y_pred = (raw_pred >= 0.5).astype(int)
            y_prob = np.clip(raw_pred, 0, 1)
        else:
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else y_pred
            
        acc = accuracy_score(y_test, y_pred)
        
        # Class 1: Fire
        prec_fire = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec_fire = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1_fire = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        
        # Class 0: No Fire
        prec_nofire = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
        rec_nofire = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
        f1_nofire = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
        
        table_2_rows.append({
            "ML model": name,
            "Fire status": "Fire",
            "Precision": round(prec_fire, 2),
            "Recall": round(rec_fire, 2),
            "Accuracy": round(acc, 2),
            "F1-score": round(f1_fire, 2)
        })
        table_2_rows.append({
            "ML model": name,
            "Fire status": "No fire",
            "Precision": round(prec_nofire, 2),
            "Recall": round(rec_nofire, 2),
            "Accuracy": round(acc, 2),
            "F1-score": round(f1_nofire, 2)
        })
        
        # Table III Regression / Stability metrics (Equations 5-9)
        reg = models_reg[name]
        reg.fit(X_train, y_train)
        pred_reg = reg.predict(X_test)
        
        mae = mean_absolute_error(y_test, pred_reg)
        mse = mean_squared_error(y_test, pred_reg)
        rmse = np.sqrt(mse)
        r2 = compute_r2_paper(y_test, pred_reg)
        rpd = compute_rpd(y_test, pred_reg)
        
        table_3_rows.append({
            "Sl. No.": len(table_3_rows) + 1,
            "Models": name,
            "MAE": round(mae, 3),
            "MSE": round(mse, 3),
            "RMSE": round(rmse, 3),
            "R^2": round(r2, 3),
            "RPD": round(rpd, 3)
        })
        
        # Save individual model
        joblib.dump(clf, MODEL_DIR / f"{name}_model.pkl")
        
    # Build DataFrames
    t2_df = pd.DataFrame(table_2_rows)
    t3_df = pd.DataFrame(table_3_rows)
    
    t2_df.to_csv(OUTPUT_DIR / "table_2_performance_analysis.csv", index=False)
    t3_df.to_csv(OUTPUT_DIR / "table_3_error_comparison.csv", index=False)
    
    print("\n" + "=" * 65)
    print("TABLE II: PERFORMANCE ANALYSIS COMPARISON OF 4 ML ALGORITHMS")
    print("=" * 65)
    print(t2_df.to_string(index=False))
    
    print("\n" + "=" * 65)
    print("TABLE III: ERROR COMPARISON OF 4 ML MODELS (RMSE, R^2, RPD)")
    print("=" * 65)
    print(t3_df.to_string(index=False))
    
    # Save Decision Tree as the production package (Best performing model in paper)
    best_package = {
        "model_name": "Decision Tree (MLSFDD Paper Winner)",
        "model": fitted_models["DT"],
        "features": FEATURES,
        "classes": [0, 1],
        "class_names": {0: "No Fire", 1: "Fire"},
        "accuracy": float(t2_df.loc[t2_df["ML model"] == "DT", "Accuracy"].iloc[0]),
        "rmse": float(t3_df.loc[t3_df["Models"] == "DT", "RMSE"].iloc[0]),
        "rpd": float(t3_df.loc[t3_df["Models"] == "DT", "RPD"].iloc[0])
    }
    
    best_path = MODEL_DIR / "best_model.pkl"
    joblib.dump(best_package, best_path)
    print(f"\nSaved production package: {best_path} (Decision Tree)")
    print("Training finished successfully.\n")

if __name__ == "__main__":
    train_and_evaluate()
