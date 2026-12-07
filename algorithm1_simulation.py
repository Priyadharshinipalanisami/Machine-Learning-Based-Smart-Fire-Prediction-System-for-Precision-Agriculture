from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

class MLSFDDDevice:
    def __init__(self, smoke_threshold=14.0, temp_threshold=35.0):
        self.smoke_threshold = smoke_threshold
        self.temp_threshold = temp_threshold
        self.model_package = None
        self._load_model()
        
    def _load_model(self):
        if MODEL_PATH.exists():
            self.model_package = joblib.load(MODEL_PATH)
        else:
            print("Warning: best_model.pkl not found. Train the model first.")
            
    def run_fire_prediction_system(self, flame: int, smoke_ppm: float, temperature_c: float, light: int):
        """
        Executes Algorithm 1 predictive logic from MLSFDD IEEE paper.
        """
        notifications = []
        led1_state = "LOW"
        buzzer_state = "OFF"
        
       
        if flame == 1:
            led1_state = "HIGH"
            buzzer_state = "ON"
            notifications.append("FLAME SENSED! Active combustion predicted.")
            
       
        if smoke_ppm > self.smoke_threshold:
            led1_state = "HIGH"
            buzzer_state = "ON"
            notifications.append(f"SMOKE ELEVATED! Smoke level: {smoke_ppm:.2f} PPM exceeds safety threshold.")
            
        
        if temperature_c > self.temp_threshold:
            led1_state = "HIGH"
            buzzer_state = "ON"
            notifications.append(f"HIGH TEMPERATURE! Current temp: {temperature_c:.1f}°C exceeds safety threshold.")
            
        
        if light == 1:
            led1_state = "HIGH"
            notifications.append("HIGH LIGHT/GLOW sensed by LDR sensor.")
            
        
        ml_prediction = "Unknown"
        ml_confidence = 0.0
        if self.model_package:
            df_in = pd.DataFrame([{
                "flame": flame,
                "smoke": smoke_ppm,
                "temperature": temperature_c,
                "light": light
            }])
            pred = self.model_package["model"].predict(df_in)[0]
            ml_prediction = "Fire" if pred == 1 else "No Fire (Normal)"
            if hasattr(self.model_package["model"], "predict_proba"):
                probs = self.model_package["model"].predict_proba(df_in)[0]
                ml_confidence = round(float(probs[pred]) * 100, 1)
        
        is_fire = (led1_state == "HIGH") or (ml_prediction == "Fire")
        
        return {
            "inputs": {
                "flame": flame,
                "smoke_ppm": smoke_ppm,
                "temperature_c": temperature_c,
                "light": light
            },
            "hardware_outputs": {
                "led1": led1_state,
                "buzzer": buzzer_state,
                "blynk_alert": len(notifications) > 0
            },
            "ml_evaluation": {
                "model_name": self.model_package.get("model_name", "Decision Tree") if self.model_package else "None",
                "predicted_status": ml_prediction,
                "confidence_percent": ml_confidence
            },
            "final_fire_status": "FIRE PREDICTED" if is_fire else "NORMAL",
            "notifications": notifications
        }

    # Backward compatibility alias
    run_fire_detection_system = run_fire_prediction_system

if __name__ == "__main__":
    device = MLSFDDDevice()
    print("Testing Normal Predictive Condition:")
    print(device.run_fire_prediction_system(flame=0, smoke_ppm=12.5, temperature_c=31.0, light=0))
    print("\nTesting Fire Predictive Condition:")
    print(device.run_fire_prediction_system(flame=1, smoke_ppm=16.8, temperature_c=42.0, light=1))
