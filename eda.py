from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parent / "data" / "fire_sensor_data.csv"
OUT_DIR = DATA_PATH.parent.parent / "eda_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
df = pd.read_csv(DATA_PATH)

print(f"Shape: {df.shape}")
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print("\nRaw Nulls:\n", df.isnull().sum())


df["time_utc"] = pd.to_datetime(df["time"], utc=True)
df["is_clock_reset"] = df["time_utc"].dt.year < 2024

# Sentinel flags before replacing with NaN
df["temp_is_neg1"] = df["temperature_c"] == -1.0
df["hum_is_missing_sentinel"] = df["humidity_percent"] == -1.0
df["press_is_default_101k"] = df["air_pressure_pa"] == 101000.0

df["temp_clean"] = df["temperature_c"].replace(-1.0, np.nan)
df["hum_clean"] = df["humidity_percent"].replace(-1.0, np.nan)
df["press_clean"] = df["air_pressure_pa"].replace(101000.0, np.nan)

# Site-relative pressure anomaly (handles altitude differences across sites)
df["press_site_anomaly"] = df["press_clean"] - df.groupby("site_id")["press_clean"].transform("median")

print("\n--- IDENTIFIER CHECKS ---")
print(f"id min={df['id'].min()}, max={df['id'].max()}, nunique={df['id'].nunique()}")
print(f"Missing id count in range: {(df['id'].max() - df['id'].min() + 1) - len(df)}")
print(f"Unique sites: {df['site_id'].nunique()} | Unique sensors: {df['sensor_ns_id'].nunique()}")

site_summary = df.groupby("site_id").agg(
    rows=("id", "count"),
    sensors=("sensor_ns_id", "nunique"),
    alerts_gt0=("fire_alert_status", lambda s: (s > 0).sum()),
    clock_resets=("is_clock_reset", "sum"),
    hum_sentinel_pct=("hum_is_missing_sentinel", lambda s: s.mean() * 100),
    press_default_pct=("press_is_default_101k", lambda s: s.mean() * 100),
    temp_mean=("temp_clean", "mean"),
    press_median=("press_clean", "median"),
)
print("\nSite Summary:\n", site_summary.round(2))

print("\n--- TEMPORAL CHECKS ---")
print("Clock-reset rows (year < 2024):", df["is_clock_reset"].sum())
valid_time = df[~df["is_clock_reset"]].sort_values(["sensor_ns_id", "time_utc"])
print("Valid UTC range:", valid_time["time_utc"].min(), "->", valid_time["time_utc"].max())


dt_sec = valid_time.groupby("sensor_ns_id")["time_utc"].diff().dt.total_seconds()
print("Sampling interval (seconds) quantiles:\n", dt_sec.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))


monthly = (
    valid_time.set_index("time_utc")
    .groupby("site_id")
    .resample("ME")["id"]
    .count()
    .unstack(level=0, fill_value=0)
)
ax = monthly.plot(kind="bar", stacked=True, figsize=(12, 5))
ax.set_title("Monthly Sensor Records by Site (Excluding Clock-Reset Rows)")
ax.set_ylabel("Row Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "01_monthly_volume_by_site.png", dpi=150)
plt.close()


print("\n--- TARGET CHECKS (fire_alert_status) ---")
print(df["fire_alert_status"].value_counts().sort_index())

alert_sensors = df[df["fire_alert_status"] > 0]["sensor_ns_id"].value_counts()
print(f"\nSensors with alerts: {len(alert_sensors)} / {df['sensor_ns_id'].nunique()}")
print("Top 10 alert sensors:\n", alert_sensors.head(10))

# Check missingness leakage against target
target_leakage = df.groupby("fire_alert_status").agg(
    count=("id", "count"),
    hum_sentinel_pct=("hum_is_missing_sentinel", lambda s: s.mean() * 100),
    press_default_pct=("press_is_default_101k", lambda s: s.mean() * 100),
    temp_mean=("temp_clean", "mean"),
    hum_mean=("hum_clean", "mean"),
    press_anom_mean=("press_site_anomaly", "mean"),
)
print("\nTarget vs Cleaned Features & Sentinel Rates:\n", target_leakage.round(3))


print("\n--- CLEANED NUMERIC SUMMARY ---")
clean_cols = ["temp_clean", "hum_clean", "press_clean", "press_site_anomaly"]
print(df[clean_cols].describe().T.round(3))

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(df["temp_clean"].dropna(), bins=60, kde=True, ax=axes[0, 0], color="tomato")
axes[0, 0].set_title("Temperature (°C) [Cleaned]")

sns.histplot(df["hum_clean"].dropna(), bins=50, kde=True, ax=axes[0, 1], color="steelblue")
axes[0, 1].set_title("Humidity (%) [Excluding -1.0 Sentinel]")

sns.histplot(df["press_clean"].dropna(), bins=60, ax=axes[1, 0], color="seagreen")
axes[1, 0].set_title("Air Pressure (Pa) [Excluding 101000.0 Default]")

sns.boxplot(
    data=df.sample(min(100_000, len(df)), random_state=42),
    x="fire_alert_status",
    y="temp_clean",
    ax=axes[1, 1],
)
axes[1, 1].set_title("Temperature (°C) by Fire Alert Status")

plt.tight_layout()
plt.savefig(OUT_DIR / "02_sensor_distributions.png", dpi=150)
plt.close()


sensor_coord_std = df.groupby("sensor_ns_id")[["latitude", "longitude"]].std().max()
print("\nMax within-sensor coordinate std:\n", sensor_coord_std)

sensor_locs = df.groupby(["sensor_ns_id", "site_id"], as_index=False).agg(
    latitude=("latitude", "first"),
    longitude=("longitude", "first"),
    alerts=("fire_alert_status", lambda s: (s > 0).sum()),
)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=sensor_locs,
    x="longitude",
    y="latitude",
    hue="site_id",
    size="alerts",
    sizes=(30, 300),
    alpha=0.8,
)
plt.title("Sensor Locations by Site (Sized by Alert Count)")
plt.tight_layout()
plt.savefig(OUT_DIR / "03_spatial_sensor_map.png", dpi=150)
plt.close()

corr_cols = [
    "fire_alert_status",
    "temp_clean",
    "hum_clean",
    "press_clean",
    "press_site_anomaly",
    "hum_is_missing_sentinel",
    "press_is_default_101k",
    "latitude",
    "longitude",
]
corr = df[corr_cols].corr(method="spearman")

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Spearman Correlation Matrix (Cleaned Features + Sentinel Flags)")
plt.tight_layout()
plt.savefig(OUT_DIR / "04_spearman_correlation.png", dpi=150)
plt.close()

print(f"\nEDA complete. Plots saved to: {OUT_DIR}")

df["time_utc"] = pd.to_datetime(df["time"], utc=True)
df["is_clock_reset"] = df["time_utc"].dt.year < 2024
# Sentinel flags before replacing with NaN
df["temp_is_neg1"] = df["temperature_c"] == -1.0
df["hum_is_missing_sentinel"] = df["humidity_percent"] == -1.0
df["press_is_default_101k"] = df["air_pressure_pa"] == 101000.0
df["temp_clean"] = df["temperature_c"].replace(-1.0, np.nan)
df["hum_clean"] = df["humidity_percent"].replace(-1.0, np.nan)
df["press_clean"] = df["air_pressure_pa"].replace(101000.0, np.nan)
# Site-relative pressure anomaly (handles altitude differences across sites)
df["press_site_anomaly"] = df["press_clean"] - df.groupby("site_id")["press_clean"].transform("median")

print("\n--- IDENTIFIER CHECKS ---")
print(f"id min={df['id'].min()}, max={df['id'].max()}, nunique={df['id'].nunique()}")
print(f"Missing id count in range: {(df['id'].max() - df['id'].min() + 1) - len(df)}")
print(f"Unique sites: {df['site_id'].nunique()} | Unique sensors: {df['sensor_ns_id'].nunique()}")
site_summary = df.groupby("site_id").agg(
    rows=("id", "count"),
    sensors=("sensor_ns_id", "nunique"),
    alerts_gt0=("fire_alert_status", lambda s: (s > 0).sum()),
    clock_resets=("is_clock_reset", "sum"),
    hum_sentinel_pct=("hum_is_missing_sentinel", lambda s: s.mean() * 100),
    press_default_pct=("press_is_default_101k", lambda s: s.mean() * 100),
    temp_mean=("temp_clean", "mean"),
    press_median=("press_clean", "median"),
)
print("\nSite Summary:\n", site_summary.round(2))
print("\n--- TEMPORAL CHECKS ---")
print("Clock-reset rows (year < 2024):", df["is_clock_reset"].sum())
valid_time = df[~df["is_clock_reset"]].sort_values(["sensor_ns_id", "time_utc"])
print("Valid UTC range:", valid_time["time_utc"].min(), "->", valid_time["time_utc"].max())
# Sampling interval per sensor
dt_sec = valid_time.groupby("sensor_ns_id")["time_utc"].diff().dt.total_seconds()
print("Sampling interval (seconds) quantiles:\n", dt_sec.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
# Monthly record volume by site
monthly = (
    valid_time.set_index("time_utc")
    .groupby("site_id")
    .resample("ME")["id"]
    .count()
    .unstack(level=0, fill_value=0)
)
ax = monthly.plot(kind="bar", stacked=True, figsize=(12, 5))
ax.set_title("Monthly Sensor Records by Site (Excluding Clock-Reset Rows)")
ax.set_ylabel("Row Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "01_monthly_volume_by_site.png", dpi=150)
plt.close()

print("\n--- TARGET CHECKS (fire_alert_status) ---")
print(df["fire_alert_status"].value_counts().sort_index())
alert_sensors = df[df["fire_alert_status"] > 0]["sensor_ns_id"].value_counts()
print(f"\nSensors with alerts: {len(alert_sensors)} / {df['sensor_ns_id'].nunique()}")
print("Top 10 alert sensors:\n", alert_sensors.head(10))
# Check missingness leakage against target
target_leakage = df.groupby("fire_alert_status").agg(
    count=("id", "count"),
    hum_sentinel_pct=("hum_is_missing_sentinel", lambda s: s.mean() * 100),
    press_default_pct=("press_is_default_101k", lambda s: s.mean() * 100),
    temp_mean=("temp_clean", "mean"),
    hum_mean=("hum_clean", "mean"),
    press_anom_mean=("press_site_anomaly", "mean"),
)
print("\nTarget vs Cleaned Features & Sentinel Rates:\n", target_leakage.round(3))

print("\n--- CLEANED NUMERIC SUMMARY ---")
clean_cols = ["temp_clean", "hum_clean", "press_clean", "press_site_anomaly"]
print(df[clean_cols].describe().T.round(3))
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(df["temp_clean"].dropna(), bins=60, kde=True, ax=axes[0, 0], color="tomato")
axes[0, 0].set_title("Temperature (°C) [Cleaned]")
sns.histplot(df["hum_clean"].dropna(), bins=50, kde=True, ax=axes[0, 1], color="steelblue")
axes[0, 1].set_title("Humidity (%) [Excluding -1.0 Sentinel]")
sns.histplot(df["press_clean"].dropna(), bins=60, ax=axes[1, 0], color="seagreen")
axes[1, 0].set_title("Air Pressure (Pa) [Excluding 101000.0 Default]")
sns.boxplot(
    data=df.sample(min(100_000, len(df)), random_state=42),
    x="fire_alert_status",
    y="temp_clean",
    ax=axes[1, 1],
)
axes[1, 1].set_title("Temperature (°C) by Fire Alert Status")
plt.tight_layout()
plt.savefig(OUT_DIR / "02_sensor_distributions.png", dpi=150)
plt.close()

sensor_coord_std = df.groupby("sensor_ns_id")[["latitude", "longitude"]].std().max()
print("\nMax within-sensor coordinate std:\n", sensor_coord_std)
sensor_locs = df.groupby(["sensor_ns_id", "site_id"], as_index=False).agg(
    latitude=("latitude", "first"),
    longitude=("longitude", "first"),
    alerts=("fire_alert_status", lambda s: (s > 0).sum()),
)
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=sensor_locs,
    x="longitude",
    y="latitude",
    hue="site_id",
    size="alerts",
    sizes=(30, 300),
    alpha=0.8,
)
plt.title("Sensor Locations by Site (Sized by Alert Count)")
plt.tight_layout()
plt.savefig(OUT_DIR / "03_spatial_sensor_map.png", dpi=150)
plt.close()

corr_cols = [
    "fire_alert_status",
    "temp_clean",
    "hum_clean",
    "press_clean",
    "press_site_anomaly",
    "hum_is_missing_sentinel",
    "press_is_default_101k",
    "latitude",
    "longitude",
]
corr = df[corr_cols].corr(method="spearman")
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Spearman Correlation Matrix (Cleaned Features + Sentinel Flags)")
plt.tight_layout()
plt.savefig(OUT_DIR / "04_spearman_correlation.png", dpi=150)
plt.close()
print(f"\nEDA complete. Plots saved to: {OUT_DIR}")
df["time_utc"] = pd.to_datetime(df["time"], utc=True)
df["is_clock_reset"] = df["time_utc"].dt.year < 2024
df["hour_utc"] = df["time_utc"].dt.hour
df["is_alert"] = (df["fire_alert_status"] > 0).astype(int)
df["temp_clean"] = df["temperature_c"].replace(-1.0, np.nan)
df["hum_clean"] = df["humidity_percent"].replace(-1.0, np.nan)
df["press_clean"] = df["air_pressure_pa"].replace(101000.0, np.nan)
df["press_site_anomaly"] = df["press_clean"] - df.groupby("site_id")["press_clean"].transform("median")
# Sample normal rows for fast plotting, keep ALL alert rows
normal_sample = df[df["is_alert"] == 0].sample(min(40_000, (df["is_alert"] == 0).sum()), random_state=42)
alerts_all = df[df["is_alert"] == 1]
plot_df = pd.concat([normal_sample, alerts_all], ignore_index=True)
# 

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
pairs = [
    ("temp_clean", "hum_clean", "Temperature (°C) vs Humidity (%)"),
    ("temp_clean", "press_site_anomaly", "Temperature (°C) vs Pressure Anomaly (Pa)"),
    ("hum_clean", "press_site_anomaly", "Humidity (%) vs Pressure Anomaly (Pa)"),
]
for ax, (x_col, y_col, title) in zip(axes, pairs):
    sns.scatterplot(
        data=normal_sample, x=x_col, y=y_col,
        alpha=0.12, s=10, color="steelblue", ax=ax, label="No Alert (0)"
    )
    sns.scatterplot(
        data=alerts_all, x=x_col, y=y_col,
        alpha=0.85, s=28, color="crimson", ax=ax, label="Alert (>0)"
    )
    ax.set_title(title)
    ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(OUT_DIR / "05_pairwise_sensor_vs_alert.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
site_sample = df.sample(min(80_000, len(df)), random_state=42)
short_site = site_sample["site_id"].str[:8]
for ax, (col, label) in zip(
    axes,
    [
        ("temp_clean", "Temperature (°C)"),
        ("hum_clean", "Humidity (%)"),
        ("press_clean", "Raw Air Pressure (Pa)"),
        ("press_site_anomaly", "Site Pressure Anomaly (Pa)"),
    ],
):
    sns.boxplot(x=short_site, y=site_sample[col], ax=ax, showfliers=False)
    ax.set_title(f"{label} by Site")
    ax.set_xlabel("site_id (prefix)")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(OUT_DIR / "06_features_by_site.png", dpi=150)
plt.close()

valid_df = df[~df["is_clock_reset"]]
hourly = valid_df.groupby("hour_utc").agg(
    temp_mean=("temp_clean", "mean"),
    hum_mean=("hum_clean", "mean"),
    press_anom_mean=("press_site_anomaly", "mean"),
    alert_rate_per_1k=("is_alert", lambda s: s.mean() * 1000),
)
print("\nHourly Cross-Feature Profile (UTC):\n", hourly.round(2))
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(hourly.index, hourly["temp_mean"], color="tomato", marker="o", label="Mean Temp (°C)")
ax1.plot(hourly.index, hourly["hum_mean"], color="steelblue", marker="s", label="Mean Humidity (%)")
ax1.set_xlabel("Hour of Day (UTC)")
ax1.set_ylabel("Temp (°C) / Humidity (%)")
ax1.set_xticks(range(24))
ax2 = ax1.twinx()
ax2.bar(hourly.index, hourly["alert_rate_per_1k"], alpha=0.25, color="crimson", label="Alert Rate (per 1,000 rows)")
ax2.set_ylabel("Alert Rate (per 1,000 rows)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
plt.title("Diurnal Comparison: Temperature, Humidity & Fire Alert Rate")
plt.tight_layout()
plt.savefig(OUT_DIR / "07_diurnal_feature_comparison.png", dpi=150)
plt.close()

 
pair_cols = ["temp_clean", "hum_clean", "press_site_anomaly", "is_alert"]
pair_sample = plot_df[pair_cols].dropna()
g = sns.pairplot(
    pair_sample,
    hue="is_alert",
    palette={0: "steelblue", 1: "crimson"},
    plot_kws={"alpha": 0.3, "s": 12},
    diag_kind="kde",
    corner=True,
)
g.fig.suptitle("Pairwise Feature Comparison (Cleaned, Non-Sentinel Rows)", y=1.02)
g.savefig(OUT_DIR / "08_pairplot_cleaned.png", dpi=150)
plt.close()

comp_table = df.groupby("is_alert")[["temp_clean", "hum_clean", "press_clean", "press_site_anomaly"]].agg(
    ["count", "mean", "median", "std"]
)
print("\nAlert (1) vs Non-Alert (0) Feature Comparison:\n", comp_table.round(3))
print(f"\nComparison plots saved to: {OUT_DIR}")