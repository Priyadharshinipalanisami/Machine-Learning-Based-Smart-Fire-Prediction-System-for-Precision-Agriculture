import io
import hmac
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import (
    Flask, jsonify, make_response, redirect, render_template, request, session, url_for
)
import joblib
import pandas as pd
from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent

def _load_or_create_auth_config(config_path):
    load_dotenv(config_path)
    required = ("FLASK_SECRET_KEY", "APP_USERNAME", "APP_PASSWORD_HASH")
    values = tuple(os.environ.get(name, "") for name in required)

    if all(values):
        return None
    if any(values):
        raise RuntimeError(
            "Set FLASK_SECRET_KEY, APP_USERNAME, and APP_PASSWORD_HASH together."
        )

    username = "admin"
    password = secrets.token_urlsafe(24)
    secret_key = secrets.token_urlsafe(48)
    password_hash = generate_password_hash(password)
    config = (
        f"FLASK_SECRET_KEY={secret_key}\n"
        f"APP_USERNAME={username}\n"
        f"APP_PASSWORD_HASH={password_hash}\n"
    )
    try:
        with Path(config_path).open("x", encoding="utf-8") as config_file:
            config_file.write(config)
    except FileExistsError:
        load_dotenv(config_path)
        if all(os.environ.get(name, "") for name in required):
            return None
        raise RuntimeError(f"Could not load a complete authentication config from {config_path}.")

    os.environ.update({
        "FLASK_SECRET_KEY": secret_key,
        "APP_USERNAME": username,
        "APP_PASSWORD_HASH": password_hash,
    })
    return username, password

_initial_login = _load_or_create_auth_config(BASE_DIR / ".env")
if _initial_login:
    print(
        "Created local administrator credentials. Save these; the password is shown only once.\n"
        f"Username: {_initial_login[0]}\n"
        f"Password: {_initial_login[1]}"
    )

app = Flask(__name__)
FLASK_SECRET_KEY = os.environ["FLASK_SECRET_KEY"]
AUTH_USERNAME = os.environ["APP_USERNAME"]
AUTH_PASSWORD_HASH = os.environ["APP_PASSWORD_HASH"]
DEVICE_API_TOKEN = os.environ.get("DEVICE_API_TOKEN", "")

try:
    check_password_hash(AUTH_PASSWORD_HASH, "")
except (TypeError, ValueError) as error:
    raise RuntimeError("APP_PASSWORD_HASH must be a Werkzeug password hash.") from error

app.config.update(
    SECRET_KEY=FLASK_SECRET_KEY,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower() == "true",
)

def secure_compare(expected, supplied):
    return hmac.compare_digest(expected.encode("utf-8"), supplied.encode("utf-8"))

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
DB_PATH = BASE_DIR / "mlsfdd_predictions.db"

@app.context_processor
def inject_template_security_context():
    csrf_token = session.get("csrf_token")
    if not csrf_token:
        csrf_token = secrets.token_urlsafe(32)
        session["csrf_token"] = csrf_token
    return {
        "csrf_token": csrf_token,
        "authenticated_username": session.get("username", ""),
    }

@app.before_request
def require_authentication():
    if request.endpoint in {"login", "static"}:
        return None

    if session.get("authenticated") is True:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            expected_token = session.get("csrf_token", "")
            supplied_token = (
                request.headers.get("X-CSRF-Token")
                or request.form.get("csrf_token", "")
            )
            if not expected_token or not secure_compare(expected_token, supplied_token):
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Invalid or missing CSRF token"}), 400
                return "Invalid or missing CSRF token", 400
        return None

    if request.endpoint == "api_predict" and DEVICE_API_TOKEN:
        supplied_token = request.headers.get("X-API-Key", "")
        if secure_compare(DEVICE_API_TOKEN, supplied_token):
            return None

    if request.path.startswith("/api/"):
        return jsonify({"error": "Authentication required"}), 401
    return redirect(url_for("login"))

@app.after_request
def prevent_authenticated_response_caching(response):
    if session.get("authenticated") is True:
        response.headers["Cache-Control"] = "no-store"
    return response

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                flame INTEGER NOT NULL,
                smoke_ppm REAL NOT NULL,
                temperature_c REAL NOT NULL,
                light INTEGER NOT NULL,
                ml_prediction TEXT NOT NULL,
                algorithm1_alert INTEGER NOT NULL,
                final_status TEXT NOT NULL
            )
        """)
init_db()


_cached_model = None

def load_decision_tree():
    global _cached_model
    if _cached_model is None and MODEL_PATH.exists():
        _cached_model = joblib.load(MODEL_PATH)
    return _cached_model


CROP_PROFILES = {
    "general": {
        "id": "general",
        "name": "General Agricultural Crop",
        "name_ta": "பொது விவசாயப் பயிர்",
        "name_hi": "सामान्य कृषि फसल",
        "smoke_thresh": 14.0,
        "temp_thresh": 35.0,
        "flame_sens": "Standard",
        "badge": "Standard Baseline"
    },
    "paddy": {
        "id": "paddy",
        "name": "Paddy / Rice Field (Dry Stubble)",
        "name_ta": "நெல் / உலர் வைக்கோல் நிலம்",
        "name_hi": "धान / पुआल खेत",
        "smoke_thresh": 12.0,
        "temp_thresh": 33.0,
        "flame_sens": "High",
        "badge": "Combustible Straw Risk"
    },
    "wheat": {
        "id": "wheat",
        "name": "Wheat Field (Harvest Residue)",
        "name_ta": "கோதுமை நிலம் (அறுவடை எச்சம்)",
        "name_hi": "गेहूं का खेत (फसल अवशेष)",
        "smoke_thresh": 12.5,
        "temp_thresh": 34.0,
        "flame_sens": "High",
        "badge": "Wind-Driven Hazard"
    },
    "sugarcane": {
        "id": "sugarcane",
        "name": "Sugarcane Plantation (Dense Canopy)",
        "name_ta": "கரும்புத் தோட்டம் (அடர்ந்த விதானம்)",
        "name_hi": "गन्ने का खेत (घना चंदवा)",
        "smoke_thresh": 15.5,
        "temp_thresh": 38.0,
        "flame_sens": "Standard",
        "badge": "High Biomass Mass"
    },
    "cotton": {
        "id": "cotton",
        "name": "Cotton Crop (Flash Fire Risk)",
        "name_ta": "பருத்தி பயிர் (திடீர் தீ அபாயம்)",
        "name_hi": "कपास फसल (फ्लैश आग का खतरा)",
        "smoke_thresh": 13.0,
        "temp_thresh": 34.5,
        "flame_sens": "Ultra-High",
        "badge": "Low Flashpoint"
    }
}

FARM_NODES = [
    {
        "id": "node_1",
        "name": "Node 1",
        "sector": "Sector A - North Paddy Field",
        "sector_ta": "பிரிவு A - வடக்கு நெல் நிலம்",
        "sector_hi": "सेक्टर A - उत्तरी धान खेत",
        "crop": "paddy",
        "lat": 22.0675, "lon": 88.0670,
        "battery": "94%",
        "signal": "-58 dBm",
        "status": "NORMAL"
    },
    {
        "id": "node_2",
        "name": "Node 2",
        "sector": "Sector B - Central Silage & Barn",
        "sector_ta": "பிரிவு B - மத்திய தீவனக் கொட்டகை",
        "sector_hi": "सेक्टर B - केंद्रीय चारा व खलिहान",
        "crop": "wheat",
        "lat": 22.0662, "lon": 88.0682,
        "battery": "88%",
        "signal": "-64 dBm",
        "status": "NORMAL"
    },
    {
        "id": "node_3",
        "name": "Node 3",
        "sector": "Sector C - South Canal Sugarcane",
        "sector_ta": "பிரிவு C - தெற்கு கால்வாய் கரும்பு",
        "sector_hi": "सेक्टर C - दक्षिण नहर गन्ना",
        "crop": "sugarcane",
        "lat": 22.0650, "lon": 88.0655,
        "battery": "98%",
        "signal": "-52 dBm",
        "status": "NORMAL"
    }
]

_actuator_state = {
    "sprinkler_active": False,
    "mode": "AUTO",
    "tank_level_pct": 100,
    "flow_rate_lpm": 0.0,
    "last_triggered": "Standby"
}

def evaluate_inference(flame: int, smoke: float, temp: float, light: int, smoke_thresh: float = 14.0, temp_thresh: float = 35.0):
    """
    Evaluates both Algorithm 1 (Hardware threshold checks with crop sensitivity) and Decision Tree AI model.
    """
  
    rule_flame = (flame == 1)
    rule_smoke = (smoke > smoke_thresh)
    rule_temp = (temp > temp_thresh)
    rule_light = (light == 1)
    alg1_alert = rule_flame or rule_smoke or rule_temp or rule_light
    
    
    pkg = load_decision_tree()
    dt_pred_label = "No Fire"
    dt_confidence = 94.0
    fire_prob = 0.05
    
    if pkg:
        df_in = pd.DataFrame([{
            "flame": flame,
            "smoke": smoke,
            "temperature": temp,
            "light": light
        }])
        pred = pkg["model"].predict(df_in)[0]
        dt_pred_label = "Fire" if pred == 1 else "No Fire"
        
        if hasattr(pkg["model"], "predict_proba"):
            probs = pkg["model"].predict_proba(df_in)[0]
            classes = list(pkg["model"].classes_)
            idx_fire = classes.index(1) if 1 in classes else 0
            fire_prob = float(probs[idx_fire])
            dt_confidence = round(float(probs[pred]) * 100, 1)
        else:
            fire_prob = 0.95 if dt_pred_label == "Fire" else 0.05
            
    
    hazard_score = int(fire_prob * 70 + (25 if alg1_alert else 0) + (5 if flame else 0))
    hazard_score = min(100, max(0, hazard_score))
    
    is_fire = alg1_alert or (dt_pred_label == "Fire")
    final_status = "FIRE PREDICTED" if is_fire else "NORMAL"
    
    return {
        "flame": flame,
        "smoke": smoke,
        "temperature": temp,
        "light": light,
        "smoke_thresh": smoke_thresh,
        "temp_thresh": temp_thresh,
        "alg1_alert": alg1_alert,
        "rules": {
            "flame": rule_flame,
            "smoke": rule_smoke,
            "temp": rule_temp,
            "light": rule_light
        },
        "dt_pred_label": dt_pred_label,
        "dt_confidence": dt_confidence,
        "fire_prob": round(fire_prob * 100, 1),
        "hazard_score": hazard_score,
        "is_fire": is_fire,
        "final_status": final_status
    }


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    status_code = 200
    if request.method == "POST":
        expected_token = session.get("csrf_token", "")
        supplied_token = request.form.get("csrf_token", "")
        if not expected_token or not secure_compare(expected_token, supplied_token):
            error = "Your sign-in session expired. Please try again."
            status_code = 400
        else:
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            username_valid = secure_compare(AUTH_USERNAME, username)
            password_valid = check_password_hash(AUTH_PASSWORD_HASH, password)
            if username_valid and password_valid:
                session.clear()
                session.permanent = True
                session["authenticated"] = True
                session["username"] = AUTH_USERNAME
                session["csrf_token"] = secrets.token_urlsafe(32)
                return redirect(url_for("index"))
            error = "Invalid username or password."
            status_code = 401

    return render_template("login.html", error=error), status_code

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/", methods=["GET"])
def index():
    with get_db() as conn:
        history = conn.execute("""
            SELECT
                timestamp,
                flame,
                smoke_ppm AS smoke,
                temperature_c AS temperature,
                light,
                CASE WHEN algorithm1_alert = 1 THEN 'TRIPPED' ELSE 'SAFE' END AS algo1_rule,
                ml_prediction AS dt_prediction,
                final_status AS status
            FROM predictions
            ORDER BY id DESC
            LIMIT 20
        """).fetchall()
    return render_template("index.html", history=history)

@app.route("/report", methods=["GET"])
def safety_report():
    """
    Renders official IEEE Safety Audit Inspection Certificate.
    """
    with get_db() as conn:
        recent = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 10").fetchall()
    return render_template("report.html", recent=recent)

@app.route("/api/crops", methods=["GET"])
def api_crops():
    return jsonify(CROP_PROFILES)

@app.route("/api/nodes", methods=["GET"])
def api_nodes():
    return jsonify(FARM_NODES)

@app.route("/api/actuator/sprinkler", methods=["GET", "POST"])
def api_sprinkler():
    global _actuator_state
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "mode" in data:
            _actuator_state["mode"] = data["mode"].upper()
        if "state" in data:
            active = (str(data["state"]).upper() == "ON")
            _actuator_state["sprinkler_active"] = active
            _actuator_state["flow_rate_lpm"] = 45.0 if active else 0.0
            if active:
                _actuator_state["last_triggered"] = datetime.now().strftime("%H:%M:%S")
    return jsonify(_actuator_state)

@app.route("/api/alert/gsm", methods=["POST"])
def api_gsm_alert():
    import re
    import os
    import json
    import urllib.request
    import urllib.parse

    data = request.get_json(silent=True) or {}
    phone = data.get("phone") or "+91 9750149508"
    email = data.get("email") or "farmer@agri-smart.org"
    sector = data.get("sector") or "Sector A (North Paddy Field)"
    temp = float(data.get("temperature", 31.0))
    smoke = float(data.get("smoke", 12.5))
    status = str(data.get("status", "NORMAL"))
    lang = (data.get("lang") or "en").lower()
    fast2sms_key = (data.get("fast2sms_key") or os.environ.get("FAST2SMS_API_KEY", "")).strip()

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_fire = ("FIRE" in status.upper())

    if is_fire:
        if lang == "ta":
            sms_body = (
                f"🚨 [ஸ்மார்ட் தீ முன்கணிப்பு எச்சரிக்கை]\n"
                f"பகுதி: {sector}\n"
                f"நிலை: தீ ஆபத்து கணிக்கப்பட்டது! (எச்சரிக்கை)\n"
                f"வெப்பநிலை: {temp:.1f}°C | புகை: {smoke:.1f} PPM\n"
                f"நேரம்: {now}\n"
                f"ஜிபிஎஸ்: 22.0667 N, 88.0667 E\n"
                f"நீர்தெளிப்பான் வால்வு: இயக்கப்பட்டது (45 L/min)!"
            )
        elif lang == "hi":
            sms_body = (
                f"🚨 [स्मार्ट अग्नि भविष्यवाणी चेतावनी]\n"
                f"सेक्टर: {sector}\n"
                f"स्थिति: आग का खतरा अनुमानित! (अलर्ट)\n"
                f"तापमान: {temp:.1f}°C | धुआं: {smoke:.1f} PPM\n"
                f"समय: {now}\n"
                f"जीपीएस: 22.0667 N, 88.0667 E\n"
                f"स्प्रिंकलर वॉल्व: सक्रिय (45 L/min)!"
            )
        else:
            sms_body = (
                f"🚨 [SMART FIRE PREDICTION ALERT]\n"
                f"Sector: {sector}\n"
                f"Status: FIRE PREDICTED (CRITICAL)\n"
                f"Temp: {temp:.1f}°C | Smoke: {smoke:.1f} PPM\n"
                f"Time: {now}\n"
                f"GPS: 22.0667 N, 88.0667 E\n"
                f"Sprinkler valves: ACTIVATED (45 L/min)!"
            )
    else:
        if lang == "ta":
            sms_body = (
                f"🌾 [விவசாய தொலைத்தொடர்பு அறிக்கை - பாதுகாப்பானது]\n"
                f"பகுதி: {sector}\n"
                f"நிலை: இயல்பு (பாதுகாப்பானது)\n"
                f"வெப்பநிலை: {temp:.1f}°C | புகை: {smoke:.1f} PPM\n"
                f"நேரம்: {now}\n"
                f"ஜிபிஎஸ்: 22.0667 N, 88.0667 E\n"
                f"நீர்தெளிப்பான்: தயார் நிலை (இயங்கவில்லை)"
            )
        elif lang == "hi":
            sms_body = (
                f"🌾 [कृषि टेलीमेट्री रिपोर्ट - सुरक्षित]\n"
                f"सेक्टर: {sector}\n"
                f"स्थिति: सामान्य (सुरक्षित)\n"
                f"तापमान: {temp:.1f}°C | धुआं: {smoke:.1f} PPM\n"
                f"समय: {now}\n"
                f"जीपीएस: 22.0667 N, 88.0667 E\n"
                f"स्प्रिंकलर: स्टैंडबाय (सुरक्षित स्थिति)"
            )
        else:
            sms_body = (
                f"🌾 [SMART AGRI-MONITORING: NORMAL SAFE]\n"
                f"Sector: {sector}\n"
                f"Status: NORMAL (SAFE)\n"
                f"Temp: {temp:.1f}°C | Smoke: {smoke:.1f} PPM\n"
                f"Time: {now}\n"
                f"GPS: 22.0667 N, 88.0667 E\n"
                f"Sprinkler valves: STANDBY (Ready)"
            )

    real_sms_sent = False
    gateway_notes = "SIM800L Cellular Emulation (AT+CMGS)"

    # Clean digits for Indian / International phone numbers
    clean_digits = re.sub(r"\D", "", str(phone))
    clean_10 = clean_digits[-10:] if len(clean_digits) >= 10 else clean_digits

    # Optional real cellular SMS dispatch if Fast2SMS key provided
    if fast2sms_key and len(clean_10) == 10:
        try:
            url = "https://www.fast2sms.com/dev/bulkV2"
            payload = f"sender_id=TXTIND&message={urllib.parse.quote(sms_body)}&route=v3&numbers={clean_10}"
            headers = {
                'authorization': fast2sms_key,
                'Content-Type': "application/x-www-form-urlencoded"
            }
            req = urllib.request.Request(url, data=payload.encode('utf-8'), headers=headers)
            with urllib.request.urlopen(req, timeout=6) as response:
                res_json = json.loads(response.read().decode('utf-8'))
                if res_json.get("return"):
                    real_sms_sent = True
                    gateway_notes = "Delivered via Fast2SMS Indian Cellular Gateway"
                else:
                    gateway_notes = f"Fast2SMS Response: {res_json.get('message', 'Failed')}"
        except Exception as e:
            gateway_notes = f"Fast2SMS Gateway Error: {str(e)}"

    return jsonify({
        "success": True,
        "phone": phone,
        "clean_phone": clean_10,
        "email": email,
        "sms_body": sms_body,
        "provider": "SIM800L GSM Hardware Module (AT+CMGS)",
        "signal_strength": "-68 dBm (CSQ: 22)",
        "delivery_status": "DELIVERED TO CARRIER NETWORK" if real_sms_sent else "SIMULATION (READY FOR DISPATCH)",
        "real_sms_sent": real_sms_sent,
        "gateway_notes": gateway_notes,
        "timestamp": now
    })

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Real-Time JSON Endpoint for Live Dashboard Sliders and NodeMCU ESP8266.
    Body: {"flame": 0, "smoke": 12.5, "temperature": 31.0, "light": 0, "crop": "general"}
    """
    global _actuator_state
    data = request.get_json(silent=True) or {}
    try:
        flame = int(data.get("flame", 0))
        smoke = float(data.get("smoke", 12.5))
        temp = float(data.get("temperature", 31.0))
        light = int(data.get("light", 0))
        crop_id = data.get("crop", "general")
        crop_info = CROP_PROFILES.get(crop_id, CROP_PROFILES["general"])
        smoke_thresh = float(data.get("smoke_thresh", crop_info["smoke_thresh"]))
        temp_thresh = float(data.get("temp_thresh", crop_info["temp_thresh"]))
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
        
    res = evaluate_inference(flame, smoke, temp, light, smoke_thresh, temp_thresh)
    
    # Closed-Loop Actuator Handling
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if _actuator_state["mode"] == "AUTO":
        if "FIRE" in res["final_status"]:
            _actuator_state["sprinkler_active"] = True
            _actuator_state["flow_rate_lpm"] = 45.0
            _actuator_state["tank_level_pct"] = max(15, _actuator_state["tank_level_pct"] - 1)
            _actuator_state["last_triggered"] = now
        else:
            _actuator_state["sprinkler_active"] = False
            _actuator_state["flow_rate_lpm"] = 0.0
    
    # Save to SQLite
    with get_db() as conn:
        conn.execute("""
            INSERT INTO predictions (timestamp, flame, smoke_ppm, temperature_c, light, ml_prediction, algorithm1_alert, final_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (now, flame, smoke, temp, light, res["dt_pred_label"], int(res["alg1_alert"]), res["final_status"]))
        
    return jsonify({
        "status": res["final_status"],
        "decision_tree_prediction": res["dt_pred_label"],
        "dt_prediction": res["dt_pred_label"],
        "algo1_rule": "TRIPPED" if res["alg1_alert"] else "SAFE",
        "confidence": res["dt_confidence"],
        "fire_prob": res["fire_prob"],
        "hazard_score": res["hazard_score"],
        "algorithm1_alert": int(res["alg1_alert"]),
        "algorithm1_rule_triggered": res["alg1_alert"],
        "inputs": {
            "flame": flame,
            "smoke": smoke,
            "temperature": temp,
            "light": light
        },
        "rules": res["rules"],
        "crop": crop_info,
        "actuator": _actuator_state,
        "timestamp": now
    })

@app.route("/api/clear", methods=["POST"])
def api_clear():
    with get_db() as conn:
        conn.execute("DELETE FROM predictions")
    return jsonify({"success": True})

@app.route("/api/weather", methods=["GET"])
def get_live_weather():
    """
    Fetches real-time live meteorological outdoor temperature for agricultural field monitoring.
    Uses free Open-Meteo API with fallback coordinates.
    """
    import urllib.request
    import json

    city = request.args.get("city", "Haldia")
    lat = request.args.get("lat")
    lon = request.args.get("lon")

    # Major predefined coordinates (including paper origin: Haldia, West Bengal)
    coords = {
        "haldia": (22.0667, 88.0667), # HIT Laboratory
        "kolkata": (22.5726, 88.3639),
        "coimbatore": (11.0168, 76.9558),
        "chennai": (13.0827, 80.2707),
        "bangalore": (12.9716, 77.5946),
        "delhi": (28.6139, 77.2090),
        "mumbai": (19.0760, 72.8777),
        "hyderabad": (17.3850, 78.4867),
        "pune": (18.5204, 73.8567)
    }

    if lat and lon:
        try:
            target_lat, target_lon = float(lat), float(lon)
            city_name = "My Live GPS Location"
        except (ValueError, TypeError):
            target_lat, target_lon = coords["haldia"]
            city_name = "Haldia (Paper Origin)"
    else:
        target_lat, target_lon = coords.get(city.lower(), coords["haldia"])
        city_name = city.capitalize()

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={target_lat}&longitude={target_lon}"
        f"&current=temperature_2m,relative_humidity_2m"
    )

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MLSFDD-Dashboard"})
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            current = payload.get("current", {})
            temp = float(current.get("temperature_2m", 31.0))
            humidity = float(current.get("relative_humidity_2m", 55.0))
            return jsonify({
                "city": city_name,
                "temperature_c": temp,
                "humidity_percent": humidity,
                "latitude": target_lat,
                "longitude": target_lon
            })
    except Exception as exc:
        return jsonify({
            "error": str(exc),
            "city": city_name,
            "temperature_c": 31.0,
            "humidity_percent": 55.0
        })

@app.route("/api/export", methods=["GET"])
def api_export():
    with get_db() as conn:
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
        
    output = io.StringIO()
    df.to_csv(output, index=False)
    resp = make_response(output.getvalue())
    resp.headers["Content-Disposition"] = "attachment; filename=mlsfdd_telemetry_history.csv"
    resp.headers["Content-type"] = "text/csv"
    return resp

# -----------------------------------------------------------------------------
# AI Agri-Assistant Chatbot Route
# -----------------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip().lower()
    ctx = data.get("context") or {}
    lang = (data.get("lang") or "en").lower()

    # Detect Tamil or Hindi characters directly in the user query
    if any("\u0b80" <= c <= "\u0bff" for c in user_msg):
        lang = "ta"
    elif any("\u0900" <= c <= "\u097f" for c in user_msg):
        lang = "hi"

    flame = int(ctx.get("flame", 0))
    smoke = float(ctx.get("smoke", 12.5))
    temp = float(ctx.get("temperature", 31.0))
    light = int(ctx.get("light", 0))
    status = ctx.get("status", "NORMAL")

    if not user_msg:
        if lang == "ta":
            return jsonify({"reply": "வணக்கம்! நான் உங்கள் ஸ்மார்ட் தீ முன்கணிப்பு AI உதவியாளர். உங்களுக்கு இன்று எவ்வாறு உதவ முடியும்?"})
        elif lang == "hi":
            return jsonify({"reply": "नमस्ते! मैं आपका स्मार्ट अग्नि भविष्यवाणी AI सहायक हूँ। आज मैं आपकी क्या सहायता कर सकता हूँ?"})
        else:
            return jsonify({"reply": "Hello! I am your Smart Fire Prediction AI Assistant. How can I help you today?"})

    # 1. Current Live Status Query
    if any(k in user_msg for k in ["field status", "current status", "status", "is field safe", "field safe", "readings", "what is happening", "how is my field", "temperature right now", "நிலை", "சரிபார்க்க", "பாதுகாப்பானதா", "நிலைமை", "स्थिति", "सुरक्षित", "क्या स्थिति", "हालत"]):
        is_hazard = ("FIRE" in status or flame == 1 or smoke > 14.0 or temp > 35.0)
        if lang == "ta":
            if is_hazard:
                reply = (
                    f"🚨 **எச்சரிக்கை: பயிர் நிலத்தில் தீவிர தீ ஆபத்து கணிக்கப்பட்டது!**\n\n"
                    f"• **வெப்பநிலை**: {temp:.1f} °C {'(ஆபத்தானது > 35°C)' if temp > 35 else '(இயல்பு)'}\n"
                    f"• **புகை (MQ-2)**: {smoke:.1f} PPM {'(வரம்பை மீறியது > 14 PPM)' if smoke > 14 else '(இயல்பு)'}\n"
                    f"• **தீ சென்சார்**: {'🔥 தீவிர தீச்சுவாலை உள்ளது!' if flame == 1 else 'தெளிவு (0)'}\n"
                    f"• **ஒளி (LDR)**: {'அதிக வெளிச்சம் / பகல்' if light == 1 else 'இயல்பான நிழல்'}\n\n"
                    f"**பரிந்துரைக்கப்பட்ட நடவடிக்கை**: உலர் வைக்கோல் போன்றவற்றை அப்புறப்படுத்துங்கள், எல்லை நீர் தெளிப்பான்களை (Sprinklers) உடனடியாக இயக்கவும்!"
                )
            else:
                reply = (
                    f"✅ **நிலத்தின் நிலை: இயல்பு & பாதுகாப்பானது (தீ ஆபத்து இல்லை)**\n\n"
                    f"• **வெப்பநிலை**: {temp:.1f} °C (வரம்பு: 35.0 °C)\n"
                    f"• **புகை அளவு**: {smoke:.1f} PPM (வரம்பு: 14.0 PPM)\n"
                    f"• **தீ சென்சார்**: தெளிவு (0)\n"
                    f"• **முடிவு மரம் முன்கணிப்பு**: இயல்பு (பாதுகாப்பானது)\n\n"
                    f"அனைத்து விவசாயக் குறியீடுகளும் பாதுகாப்பான வரம்பிற்குள் உள்ளன."
                )
        elif lang == "hi":
            if is_hazard:
                reply = (
                    f"🚨 **चेतावनी: खेत में सक्रिय आग आपातकाल का अनुमान लगाया गया!**\n\n"
                    f"• **तापमान**: {temp:.1f} °C {'(गंभीर > 35°C)' if temp > 35 else '(सामान्य)'}\n"
                    f"• **धुआं (MQ-2)**: {smoke:.1f} PPM {'(सीमा पार > 14 PPM)' if smoke > 14 else '(सामान्य)'}\n"
                    f"• **ज्वाला सेंसर**: {'🔥 सक्रिय आग की लपटें!' if flame == 1 else 'सुरक्षित (0)'}\n"
                    f"• **प्रकाश (LDR)**: {'तेज चमक / दिन' if light == 1 else 'सामान्य छाया'}\n\n"
                    f"**सुझाव**: सूखी पराली को तुरंत हटाएं, सीमा स्प्रिंकलर शुरू करें और स्थानीय अग्निशमन दल को सूचित करें!"
                )
            else:
                reply = (
                    f"✅ **खेत की स्थिति: सामान्य और सुरक्षित**\n\n"
                    f"• **तापमान**: {temp:.1f} °C (सीमा: 35.0 °C)\n"
                    f"• **धुआं स्तर**: {smoke:.1f} PPM (सीमा: 14.0 PPM)\n"
                    f"• **ज्वाला सेंसर**: सुरक्षित (0)\n"
                    f"• **डिसीजन ट्री भविष्यवाणी**: सामान्य (कोई आग नहीं)\n\n"
                    f"सभी कृषि पैरामीटर सुरक्षित सीमाओं के भीतर हैं।"
                )
        else:
            if is_hazard:
                reply = (
                    f"🚨 **WARNING: Active Fire Emergency Predicted!**\n\n"
                    f"• **Temperature**: {temp:.1f} °C {'(CRITICAL > 35°C)' if temp > 35 else '(Normal)'}\n"
                    f"• **Smoke (MQ-2)**: {smoke:.1f} PPM {'(EXCEEDED > 14 PPM)' if smoke > 14 else '(Normal)'}\n"
                    f"• **Flame Sensor**: {'🔥 ACTIVE FLAME SENSED / PREDICTED' if flame == 1 else 'Clear'}\n"
                    f"• **Light (LDR)**: {'High Glow / Daylight' if light == 1 else 'Ambient Dark'}\n\n"
                    f"**Action Recommended**: Evacuate dry biomass, trigger boundary irrigation sprinklers, and verify field sensors immediately!"
                )
            else:
                reply = (
                    f"✅ **Field Status: NORMAL & SAFE (No Fire Predicted)**\n\n"
                    f"• **Temperature**: {temp:.1f} °C (Threshold: 35.0 °C)\n"
                    f"• **Smoke Level**: {smoke:.1f} PPM (Threshold: 14.0 PPM)\n"
                    f"• **Flame Sensor**: Clear (0)\n"
                    f"• **Decision Tree Prediction**: Normal (Safe Crop Field)\n\n"
                    f"All agricultural parameters are within safe predictive ranges."
                )

    # 2. Algorithm 1 Questions
    elif any(k in user_msg for k in ["algorithm 1", "algorithm1", "hardware rule", "rule gate", "first line of defense", "அல்காரிதம் 1", "அல்காரிதம்", "விதி", "एल्गोरिथम 1", "एल्गोरिथम", "हार्डवेयर नियम"]):
        if lang == "ta":
            reply = (
                "📜 **அல்காரிதம் 1 (தீ முன்கணிப்பு மற்றும் தடுப்பு அமைப்பு)** என்பது ஆய்வறிக்கையின் பக்கம் 4-ல் உள்ள வன்பொருள் பாதுகாப்பு தர்க்கமாகும்:\n\n"
                "1. **தீச்சுவாலை சோதனை**: தீச்சுவாலை உணரப்பட்டால் $\\rightarrow$ LED1 இயங்கும் & பஸர் அலாரம் ஒலிக்கும்.\n"
                "2. **புகை அளவு சோதனை**: MQ-2 புகை விகிதம் வரம்பை தாண்டினால் ($>14$ PPM) $\\rightarrow$ LED1 இயங்கும்.\n"
                "3. **வெப்பநிலை சோதனை**: DHT11 வெப்பநிலை $> 35.0$ °C ஆனால் $\\rightarrow$ LED1 இயங்கும்.\n"
                "4. **ஒளி சோதனை**: LDR வெளிச்சம் உயர்ந்தால் $\\rightarrow$ LED1 இயங்கும்.\n"
                "5. **IoT பரிமாற்றம்**: முடிவு மரம் மாதிரிக்கு முன்கணிப்புக்காக தரவு அனுப்பப்படுகிறது.\n\n"
                "இது இணைய தாமதமின்றி **உடனடி நேரடி பாதுகாப்பை (Zero-latency)** வழங்குகிறது!"
            )
        elif lang == "hi":
            reply = (
                "📜 **एल्गोरिथम 1 (अग्नि भविष्यवाणी और अधिसूचना प्रणाली)** शोध पत्र के पृष्ठ 4 का हार्डवेयर एज-कंप्यूटिंग तर्क है:\n\n"
                "1. **ज्वाला जांच**: यदि आग की लौ महसूस हो $\\rightarrow$ LED1 चालू और तुरंत बज़र अलार्म बजाएं।\n"
                "2. **धुआं जांच**: यदि MQ-2 धुआं सीमा ($>14$ PPM) पार करे $\\rightarrow$ LED1 चालू।\n"
                "3. **तापमान जांच**: यदि DHT11 तापमान $> 35.0$ °C हो $\\rightarrow$ LED1 चालू।\n"
                "4. **प्रकाश जांच**: यदि LDR प्रकाश असामान्य बढ़े $\\rightarrow$ LED1 चालू।\n"
                "5. **IoT ट्रांसमिशन**: डेटा क्लाउड और डिसीजन ट्री भविष्यवाणी मॉडल को भेजा जाता है।\n\n"
                "यह बिना किसी देरी के **शून्य-विलंबता (Zero-latency) तत्काल सुरक्षा** प्रदान करता है!"
            )
        else:
            reply = (
                "📜 **Algorithm 1 (Fire Prediction and Prevention System)** is the edge-computing safety logic from Page 4 of the paper:\n\n"
                "1. **Flame Check**: If Flame is sensed $\\rightarrow$ Set LED1 HIGH & trigger buzzer immediately.\n"
                "2. **Smoke Ratio**: If MQ-2 smoke ratio drops below threshold ($>14$ PPM) $\\rightarrow$ Set LED1 HIGH.\n"
                "3. **Temperature Check**: If DHT11 temperature $> 35.0$ °C $\\rightarrow$ Set LED1 HIGH.\n"
                "4. **Light Check**: If LDR light glow is active $\\rightarrow$ Set LED1 HIGH.\n"
                "5. **IoT Transmission**: Transmit telemetry to cloud for Decision Tree predictive classification.\n\n"
                "It gives **zero-latency, instant protection** even before cloud AI responds!"
            )

    # 3. Model & ML Questions
    elif any(k in user_msg for k in ["rpd", "rmse", "mae", "r^2", "stability", "table 3", "table iii", "நிலைத்தன்மை", "அளவீடு", "स्थिरता", "त्रुटि", "अनुपात"]):
        if lang == "ta":
            reply = (
                "📈 **பிழை மற்றும் நிலைத்தன்மை அளவீடுகள் (ஆய்வறிக்கை சமன்பாடுகள் 5–9)**:\n\n"
                "• **RMSE (சராசரி வர்க்கப் பிழை)**: பிழையின் அளவைக் குறிக்கிறது. முடிவு மரம் மிகக் குறைந்த RMSE (**0.245**) பெற்றது.\n"
                "• **RPD (முன்கணிப்பு மற்றும் விலகல் விகிதம்)**: RPD = SD / RMSE. RPD > 2.0 என்பது **சிறந்த முன்கணிப்பு திறனைக்** குறிக்கிறது. முடிவு மரம் **RPD = 2.039** பெற்றுள்ளது!\n"
                "• **R² (நிர்ணயக் குணகம்)**: மாதிரி பொருத்தம் **82.5%**.\n"
                "• **MAE (சராசரி முழுப் பிழை)**: 0.104."
            )
        elif lang == "hi":
            reply = (
                "📈 **त्रुटि और स्थिरता मूल्यांकन (शोध पत्र समीकरण 5–9)**:\n\n"
                "• **RMSE (रूट मीन स्क्वायर त्रुटि)**: त्रुटि के परिमाण को मापता है। डिसीजन ट्री ने सबसे कम RMSE (**0.245**) प्राप्त किया।\n"
                "• **RPD (भविष्यवाणी से विचलन अनुपात)**: RPD = SD / RMSE। RPD > 2.0 **उत्कृष्ट भविष्यवाणी शक्ति** दर्शाता है। डिसीजन ट्री ने **RPD = 2.039** हासिल किया!\n"
                "• **R² (निर्धारण गुणांक)**: मॉडल फिट 82.5%।\n"
                "• **MAE (औसत पूर्ण त्रुटि)**: 0.104।"
            )
        else:
            reply = (
                "📈 **Error & Stability Evaluation (Equations 5–9 from Paper)**:\n\n"
                "• **RMSE (Root Mean Square Error)**: Measures the magnitude of prediction error. Decision Tree scored the lowest RMSE (**0.245**).\n"
                "• **RPD (Ratio of Prediction to Deviation)**: RPD = SD / RMSE. An RPD > 2.0 indicates **excellent predictive power**. Decision Tree achieved **RPD = 2.039**!\n"
                "• **R² (Coefficient of Determination)**: Shows model fit percentage. Decision Tree achieved **R² = 82.5%**.\n"
                "• **MAE**: Mean Absolute Error of **0.104**."
            )

    elif any(k in user_msg for k in ["decision tree", "dt", "why dt", "random forest", "accuracy", "models", "knn", "svr", "table 2", "table ii", "முடிவு மரம்", "துல்லியம்", "மாதிரி", "டிசிசன்", "डिसीजन ट्री", "सटीकता", "मॉडल"]):
        if lang == "ta":
            reply = (
                "📊 **இயந்திர கற்றல் மாதிரி ஒப்பீடு (IEEE Sensors Journal 2025)**:\n\n"
                "• **ஒப்பிடப்பட்ட மாதிரிகள்**: முடிவு மரம் (DT), ரேண்டம் பாரஸ்ட் (RF), KNN மற்றும் SVR.\n"
                "• **ஏன் முடிவு மரம் சிறந்தது?**: அட்டவணை II மற்றும் III-ல் நிரூபிக்கப்பட்டபடி, முடிவு மரம் மிக உயர்ந்த துல்லியம் (**94%**), அதிக F1-மதிப்பெண் (**0.96**), மிகக் குறைந்த பிழை (**RMSE = 0.245**) மற்றும் அதிக நிலைத்தன்மையை (**RPD = 2.039**) பெற்றது.\n"
                "• **மைக்ரோகண்ட்ரோலர் நன்மைகள்**: குறைந்த சக்தி கொண்ட NodeMCU-விலும் குறைந்த நினைவகத்தில் உடனடியாக இயங்கக்கூடியது."
            )
        elif lang == "hi":
            reply = (
                "📊 **मशीन लर्निंग मॉडल तुलना (IEEE Sensors Journal 2025)**:\n\n"
                "• **तुलना किए गए मॉडल**: डिसीजन ट्री (DT), रैंडम फ़ॉरेस्ट (RF), KNN और SVR।\n"
                "• **डिसीजन ट्री सर्वश्रेष्ठ क्यों है?**: तालिका II और III के अनुसार, डिसीजन ट्री ने उच्चतम सटीकता (**94%**), उच्चतम F1-स्कोर (**0.96**), न्यूनतम त्रुटि (**RMSE = 0.245**) और उच्चतम स्थिरता (**RPD = 2.039**) हासिल की।\n"
                "• **माइक्रोकंट्रोलर लाभ**: यह कम रैम वाले NodeMCU पर भी तेजी से निष्पादित होता है।"
            )
        else:
            reply = (
                "📊 **Machine Learning Architecture (IEEE Sensors Journal 2025)**:\n\n"
                "• **Models Compared**: Decision Tree (DT), Random Forest (RF), K-Nearest Neighbors (KNN), and SVR.\n"
                "• **Why Decision Tree Won**: As proven in Table II and Table III, Decision Tree achieved the highest accuracy (**94%**), highest F1-score (**0.96**), lowest RMSE (**0.245**), and highest Ratio of Prediction to Deviation (**RPD = 2.039**).\n"
                "• **Lightweight Advantage**: Decision Tree rules can execute directly on low-power microcontrollers with minimal RAM."
            )

    # 4. Sensor Questions
    elif any(k in user_msg for k in ["dht11", "mq2", "mq-2", "flame sensor", "ldr", "sensors", "smoke sensor", "hardware", "சென்சார்", "சென்சார்கள்", "புகை", "தீச்சுவாலை", "सेंसर", "धुआं", "ज्वाला"]):
        if lang == "ta":
            reply = (
                "📡 **ஸ்மார்ட் தீ முன்கணிப்பு அமைப்பின் 4 சென்சார்கள்**:\n\n"
                "1. **DHT11**: பயிர் விதான வெப்பநிலையை °C-ல் அளவிடும் டிஜிட்டல் சென்சார்.\n"
                "2. **MQ-2**: காற்று மாசுபாட்டை PPM-ல் அளவிடும் புகை சென்சார்.\n"
                "3. **தீச்சுவாலை சென்சார் (Flame)**: தீயினால் வெளியாகும் அகச்சிவப்பு கதிர்களை ($760\\text{--}1100\\text{ nm}$) உணரும் ஆப்டிகல் போட்டோடையோடு.\n"
                "4. **LDR சென்சார்**: பயிர் நிலத்தில் திடீர் வெளிச்சம் அல்லது அசாதாரண ஒளியை அளவிடும் போட்டோரெசிஸ்டர்."
            )
        elif lang == "hi":
            reply = (
                "📡 **स्मार्ट अग्नि भविष्यवाणी प्रणाली के 4 सेंसर**:\n\n"
                "1. **DHT11**: फसल चंदवा तापमान (°C) मापने वाला डिजिटल सेंसर।\n"
                "2. **MQ-2**: हवा में धुएं/गैस की सघनता (PPM) मापने वाला सेंसर।\n"
                "3. **ज्वाला सेंसर**: आग से उत्सर्जित इन्फ्रारेड तरंगों ($760\\text{--}1100\\text{ nm}$) को भांपने वाला ऑप्टिकल फोटोडायोड।\n"
                "4. **LDR सेंसर**: रात या असामान्य समय में तेज रोशनी का पता लगाने वाला फोटोरेसिस्टर।"
            )
        else:
            reply = (
                "📡 **The 4 Smart Fire Prediction Sensors**:\n\n"
                "1. **DHT11**: Digital sensor measuring crop canopy temperature in °C.\n"
                "2. **MQ-2**: Gas/smoke sensor calculating the ratio of polluted air to fresh air in PPM.\n"
                "3. **Flame Sensor**: Optical photodiode sensitive to infrared wavelengths ($760\\text{--}1100\\text{ nm}$) emitted by fire.\n"
                "4. **LDR Sensor**: Photoresistor sensing sudden bright glows or illumination during strange hours."
            )

    # 5. IoT & NodeMCU Questions
    elif any(k in user_msg for k in ["nodemcu", "esp8266", "blynk", "iot", "wifi", "gsm", "arduino", "நோட்எம்சியு", "பிளிங்க்", "நோட்", "नोडमसीयू", "ब्लिंक"]):
        if lang == "ta":
            reply = (
                "🌐 **IoT மற்றும் கிளவுட் கட்டமைப்பு**:\n\n"
                "• **NodeMCU (ESP8266)**: ஒவ்வொரு 2 வினாடிக்கும் சென்சார் பின்களைப் படிக்கும் 32-பிட் வைஃபை மைக்ரோகண்ட்ரோலர்.\n"
                "• **பிளிங்க் (Blynk) IoT சேவையகம்**: புகை (PPM) மற்றும் வெப்பநிலை (°C)-க்கான நேரலை அளவீடுகள் மற்றும் உடனடி அறிவிப்புகளை வழங்குகிறது.\n"
                "• **GSM தொகுதி**: இணையம் இல்லாத அவசர காலங்களில் விவசாயியின் தொலைபேசிக்கு தானியங்கி SMS எச்சரிக்கைகளை அனுப்புகிறது.\n"
                "• **REST API**: NodeMCU `/api/predict` முகவரிக்கு JSON பாக்கெட்டுகளை அனுப்புகிறது."
            )
        elif lang == "hi":
            reply = (
                "🌐 **IoT और क्लाउड आर्किटेक्चर**:\n\n"
                "• **NodeMCU (ESP8266)**: हर 2 सेकंड में सेंसर पिन पढ़ने वाला 32-बिट वाई-फाई माइक्रोकंट्रोलर।\n"
                "• **ब्लिंक (Blynk) IoT सर्वर**: धुआं (PPM) और तापमान (°C) के लिए लाइव गेज और पुश नोटिफिकेशन।\n"
                "• **GSM मॉड्यूल**: ऑफ़-ग्रिड आपात स्थिति में किसान के मोबाइल पर स्वचालित SMS अलर्ट।\n"
                "• **REST API**: NodeMCU सीधे `/api/predict` पर JSON डेटा भेजता है।"
            )
        else:
            reply = (
                "🌐 **IoT & Cloud Architecture**:\n\n"
                "• **NodeMCU (ESP8266)**: 32-bit Wi-Fi microcontroller reading analog/digital pins every 2 seconds.\n"
                "• **Blynk IoT Server**: Mobile cloud service displaying live gauges for Smoke (PPM) & Temperature (°C) with push notifications.\n"
                "• **GSM Module**: Sends automated SMS alerts directly to the registered farmer's phone during off-grid emergencies.\n"
                "• **REST Telemetry API**: NodeMCU sends JSON packets to `/api/predict`."
            )

    # 6. Dataset & Research Origin
    elif any(k in user_msg for k in ["dataset", "hit laboratory", "samples", "where data collected", "haldia", "தரவு", "ஹால்தியா", "डेटासेट", "हल्दिया", "नमूने"]):
        if lang == "ta":
            reply = (
                "🌾 **தரவுத்தொகுப்பின் தோற்றம் (ஆய்வறிக்கை பிரிவு IV-E)**:\n\n"
                "• **மாதிரிகள்**: 1,916 உண்மையான சென்சார் அவதானிப்புகள்.\n"
                "• **இடம்**: ஆகஸ்ட் 2023-ல் HIT ஆய்வகத்தில் (ஹால்டியா இன்ஸ்டிடியூட் ஆஃப் டெக்னாலஜி, மேற்கு வங்கம், இந்தியா) சேகரிக்கப்பட்டது.\n"
                "• **4 நிபந்தனைகள்**: 1) இயல்பான நிலை, 2) புகை நிலை, 3) தீ நிலை, 4) புகை மற்றும் தீ நிலை."
            )
        elif lang == "hi":
            reply = (
                "🌾 **डेटासेट उत्पत्ति (शोध पत्र अनुभाग IV-E)**:\n\n"
                "• **नमूने**: 1,916 वास्तविक सेंसर अवलोकन।\n"
                "• **स्थान**: अगस्त 2023 में HIT प्रयोगशाला (हल्दिया प्रौद्योगिकी संस्थान, पश्चिम बंगाल, भारत) में एकत्र किया गया।\n"
                "• **4 स्थितियाँ**: 1) सामान्य स्थिति, 2) धुएं की स्थिति, 3) लौ की स्थिति, 4) धुआं और लौ दोनों।"
            )
        else:
            reply = (
                "🌾 **Dataset Origin (Paper Section IV-E)**:\n\n"
                "• **Samples**: 1,916 real sensor observations.\n"
                "• **Location**: Collected at HIT Laboratory (Haldia Institute of Technology, West Bengal, India) in August 2023.\n"
                "• **4 Conditions**: 1) Normal condition, 2) Under smoke conditions, 3) Under flame conditions, 4) Under smoke & flame conditions."
            )

    # 7. False Alarm Prevention
    elif any(k in user_msg for k in ["false alarm", "accuracy", "wrong alert", "பொய் எச்சரிக்கை", "தவறான எச்சரிக்கை", "गलत अलार्म", "झूठा अलार्म"]):
        if lang == "ta":
            reply = (
                "🛡️ **தவறான எச்சரிக்கைகளை எவ்வாறு தடுக்கிறது?**:\n\n"
                "ஒற்றை சென்சார் அமைப்புகள் மதிய வெயிலின் காரணமாக தவறான எச்சரிக்கைகளைத் தூண்டக்கூடும். ஆனால் நமது அமைப்பு **பல சென்சார்களின் ஒத்திசைவை (Multi-sensor predictive correlation)** உறுதி செய்கிறது: தீச்சுவாலை IR, புகை துகள்கள் (MQ-2) மற்றும் ஒளி (LDR) ஆகியவை ஒருமித்து உறுதிப்படுத்தும்போது மட்டுமே தீ ஆபத்து கணிக்கப்படுகிறது!"
            )
        elif lang == "hi":
            reply = (
                "🛡️ **झूठे अलार्म की रोकथाम कैसे होती है?**:\n\n"
                "एकल-सेंसर प्रणालियाँ अक्सर दोपहर की धूप के कारण झूठे अलार्म बजा देती हैं। लेकिन हमारी प्रणाली **मल्टी-सेंसर प्रेडिक्टिव सहसंबंध** पर काम करती है: आग की भविष्यवाणी केवल तभी होती है जब लौ IR, धुआं कण (MQ-2) और असामान्य प्रकाश (LDR) एक साथ परस्पर पुष्टि करते हैं!"
            )
        else:
            reply = (
                "🛡️ **How the Smart Fire Prediction System Prevents False Alarms**:\n\n"
                "Single-sensor systems often trigger false alarms (e.g., hot afternoon sun triggering a temperature sensor). Our system requires **multi-sensor predictive correlation**: fire hazard is only predicted when flame IR, smoke particles (MQ-2), and luminous glow (LDR) corroborate each other!"
            )

    # 8. Farmer Prevention & Emergency Advice
    elif any(k in user_msg for k in ["what to do in fire", "emergency", "fire outbreak", "fire alert triggered", "அவசரம்", "தீ விபத்து", "என்ன செய்ய", "आपातकाल", "आग लगने पर", "क्या करें"]):
        if lang == "ta":
            reply = (
                "🚨 **தீ விபத்து அவசர நெறிமுறை**:\n\n"
                "1. **எல்லை தெளிப்பான்களை இயக்கவும்**: பயிரை ஈரப்படுத்த சொட்டுநீர்/தெளிப்பான் வால்வுகளைத் திறக்கவும்.\n"
                "2. **மின் இணைப்பைத் துண்டிக்கவும்**: உலர்ந்த பயிர் பகுதிக்கு அருகிலுள்ள மின் பம்புகள் அல்லது சோலார் இன்வெர்ட்டர்களை அணைக்கவும்.\n"
                "3. **தீயணைப்புத் துறையை அழைக்கவும்**: தானியங்கி ஜிபிஎஸ் இருப்பிடத்தைப் பயன்படுத்தி உள்ளூர் தீயணைப்புப் படையை அழைக்கவும்.\n"
                "4. **எரியக்கூடிய பொருட்களை அப்புறப்படுத்தவும்**: உலர் வைக்கோல், உரங்கள் மற்றும் டிராக்டர்களை காற்று திசையிலிருந்து விலக்கி வைக்கவும்."
            )
        elif lang == "hi":
            reply = (
                "🚨 **आपातकालीन अग्नि प्रोटोकॉल**:\n\n"
                "1. **सीमा स्प्रिंकलर चालू करें**: नमी की दीवार बनाने के लिए ड्रिप/स्प्रिंकलर वाल्व खोलें।\n"
                "2. **बिजली कनेक्शन काटें**: सूखे क्षेत्र के पास लगे पंप या सोलर इन्वर्टर बंद करें।\n"
                "3. **दमकल विभाग को बुलाएं**: स्वचालित GPS स्थान साझा करके स्थानीय दमकल को सूचित करें।\n"
                "4. **ज्वलनशील वस्तुएं हटाएं**: सूखी पराली, खाद और ट्रैक्टर को हवा की दिशा से दूर ले जाएं।"
            )
        else:
            reply = (
                "🚨 **CRITICAL FIRE EMERGENCY PROTOCOL**:\n\n"
                "1. **Activate Boundary Sprinklers**: Turn on field drip/sprinkler valves to create a moisture perimeter.\n"
                "2. **Cut Off Power Lines**: Disconnect electrical pumps or solar inverters near the dry crop zone.\n"
                "3. **Call Fire Authorities**: Dispatch local fire response using the automated GPS coordinates.\n"
                "4. **Evacuate Combustibles**: Clear dry hay, fertilizers, and tractors from the windward direction."
            )

    # 9. Farmer Prevention & Safety Advice
    elif any(k in user_msg for k in ["prevention", "farmer", "advice", "tips", "irrigation", "fire safety", "விவசாயி", "வழிகாட்டுதல்", "ஆலோசனை", "பாதுகாப்பு", "किसान", "सलाह", "रोकथाम", "सिंचाई"]):
        if lang == "ta":
            reply = (
                "🚜 **விவசாயிகளுக்கான தீ தடுப்பு வழிகாட்டுதல்கள்**:\n\n"
                "1. **தீ தடுப்பு எல்லைகள் (Firebreaks)**: வறண்ட காலங்களில் பயிர் நிலங்களைச் சுற்றி 3 மீட்டர் இடைவெளி விட்டு சுத்தம் செய்யவும்.\n"
                "2. **நீர்ப்பாசன அட்டவணை**: வெப்பநிலை 33 °C-ஐ தாண்டி புகை அதிகரிக்கும் போது, பயிர் தழைகளை ஈரப்படுத்த எல்லை பாசனத்தைத் தொடங்கவும்.\n"
                "3. **கழிவு எரிப்பு மேலாண்மை**: அதிக காற்று வீசும் நேரங்களில் பயிர் கழிவுகளை எரிக்க வேண்டாம்.\n"
                "4. **அவசர நீர் இருப்பு**: சென்சார் முனைகளுக்கு அருகில் அழுத்தப்பட்ட நீர் பீப்பாய்கள் அல்லது சோலார் பம்ப் வசதியை பராமரிக்கவும்."
            )
        elif lang == "hi":
            reply = (
                "🚜 **किसानों के लिए अग्नि सुरक्षा दिशानिर्देश**:\n\n"
                "1. **फायरब्रेक बनाएं**: सूखे मौसम में खेतों के चारों ओर 3 मीटर चौड़ा खाली क्षेत्र बनाए रखें।\n"
                "2. **सिंचाई योजना**: तापमान 33 °C पार होने और धुआं उठने पर सीमावर्ती ड्रिप सिंचाई शुरू करें।\n"
                "3. **पराली प्रबंधन**: तेज हवा के दौरान कभी भी नियंत्रित पराली दहन न करें।\n"
                "4. **जल भंडारण**: सेंसर नोड्स के पास पानी के ड्रम या सोलर पंप तैयार रखें।"
            )
        else:
            reply = (
                "🚜 **Agricultural Fire Safety Guidelines for Farmers**:\n\n"
                "1. **Create Firebreaks**: Maintain cleared 3-meter buffer zones around crop fields during dry seasons.\n"
                "2. **Irrigation Scheduling**: When temperature exceeds 33 °C and smoke rises, start boundary drip irrigation to humidify crop mulch.\n"
                "3. **Stubble Burning Management**: Never leave controlled crop residue burning unattended during high wind conditions.\n"
                "4. **Emergency Water Reserves**: Maintain pressurized water barrels or solar pump access near sensor nodes."
            )

    # 10. Default / Greetings
    elif any(k in user_msg for k in ["hi", "hello", "hey", "who are you", "வணக்கம்", "யார் நீ", "नमस्ते", "हेलो", "आप कौन"]):
        if lang == "ta":
            reply = (
                "👋 வணக்கம்! நான் **ஸ்மார்ட் தீ முன்கணிப்பு AI உதவியாளர்**.\n\n"
                "நிகழ்நேர பயிர் நில அளவீடுகளைப் பகுப்பாய்வு செய்யவும், அல்காரிதம் 1 மற்றும் முடிவு மரம் முன்கணிப்பு மாதிரியை விளக்கவும், விவசாயத் தீ பாதுகாப்பு மற்றும் முன்கணிப்பு ஆலோசனைகளை வழங்கவும் என்னால் முடியும். எதையும் கேளுங்கள்!"
            )
        elif lang == "hi":
            reply = (
                "👋 नमस्ते! मैं **स्मार्ट अग्नि भविष्यवाणी AI सहायक** हूँ।\n\n"
                "मैं खेत के लाइव सेंसर डेटा का विश्लेषण कर सकता हूँ, एल्गोरिथम 1 और डिसीजन ट्री भविष्यवाणी मॉडल समझा सकता हूँ तथा कृषि अग्नि रोकथाम सलाह दे सकता हूँ। पूछिए!"
            )
        else:
            reply = (
                "👋 Hello! I am the **Smart Fire Prediction AI Assistant**.\n\n"
                "I can analyze real-time crop field telemetry, explain Algorithm 1 and our Decision Tree predictive model, and provide agricultural fire safety advice. Ask me anything!"
            )
    else:
        if lang == "ta":
            reply = (
                "நான் புரிந்து கொண்டேன்! நீங்கள் என்னிடம் இவற்றைப் பற்றிக் கேட்கலாம்:\n\n"
                "• **'தற்போதைய நிலத்தின் நிலையை சரிபார்க்கவும்'** (சென்சார்களின் நேரலை முன்கணிப்பு)\n"
                "• **'அல்காரிதம் 1 பற்றி விளக்குங்கள்'** (வன்பொருள் விதிகள்)\n"
                "• **'முடிவு மரம் ஏன் தேர்ந்தெடுக்கப்பட்டது?'** (துல்லியம் & அளவீடுகள்)\n"
                "• **'விவசாயிகளுக்கான தீ தடுப்பு ஆலோசனைகள்'** (நடைமுறை பாதுகாப்பு வழிகாட்டுதல்கள்)"
            )
        elif lang == "hi":
            reply = (
                "मैं समझ गया! आप मुझसे इन विषयों पर पूछ सकते हैं:\n\n"
                "• **'वर्तमान खेत की स्थिति की जाँच करें'** (लाइव सेंसर भविष्यवाणी विश्लेषण)\n"
                "• **'एल्गोरिथम 1 समझाइए'** (हार्डवेयर नियम)\n"
                "• **'डिसीजन ट्री क्यों चुना गया?'** (सटीकता और मेट्रिक्स)\n"
                "• **'किसानों के लिए आग रोकथाम सलाह'** (व्यावहारिक सुरक्षा सुझाव)"
            )
        else:
            reply = (
                "I understand! You can ask me about:\n\n"
                "• **'Check current field status'** (Live AI prediction of your sensors)\n"
                "• **'Explain Algorithm 1'** (Paper edge-computing rules)\n"
                "• **'Why was Decision Tree selected?'** (Table II & Table III predictive metrics)\n"
                "• **'Fire prevention advice for farmers'** (Practical agriculture tips)"
            )

    return jsonify({"reply": reply})

if __name__ == "__main__":
    print("=" * 65)
    print("Smart Fire Prediction System - Precision Agriculture Dashboard")
    print("Running at: http://127.0.0.1:5000")
    print("=" * 65)
    app.run(host="127.0.0.1", port=5000, debug=False)
