# AI-Controlled Building Ventilation System for Heat Reduction

Predictive physical airflow regulation for a two-zone insulated model room.
ML is restricted to forecasting; a constrained MPC controller decides fan speeds and damper angles, and a deterministic safety layer can override any command.

## Project Structure
- `src/ventilation/physics.py` — Two-zone thermal, humidity, CO2, and psychrometric enthalpy simulator.
- `src/ventilation/controllers.py` — Baselines (`AlwaysOnController`, `ThermostatController`, `PIDController`, `RuleBasedFallbackController`).
- `src/ventilation/safety.py` — Deterministic safety layer (smoke/fire stop, CO2 ceiling, min ventilation, rate limits, manual override, sensor/network fallback).
- `src/ventilation/calibration.py` — CSV `DataLogger` and `fit_thermal_params` (`scipy.optimize.least_squares`).
- `src/ventilation/forecasting.py` — 10/20/30-min forecasters (`Persistence`, `Physics`, `GBDT`, `LSTM`) with day-split MAE evaluation.
- `src/ventilation/mpc.py` — Constrained MPC with enthalpy free-cooling check, CO2 purge, and actuator wear penalty.
- `src/ventilation/mqtt_security.py` — MQTT TLS client (env-based credentials, no secrets in repo), command validation, and JSONL audit log.
- `src/ventilation/dashboard.py` — FastAPI + live web dashboard (`/`).
- `src/ventilation/evaluate.py` — Multi-run benchmark comparing all controllers.
- `firmware/esp32_s3/` — PlatformIO ESP32-S3 firmware with TCA9548A I2C mux, SHT45 x3, SCD41, INA219, 25 kHz PWM fans, 50 Hz servos, hardware watchdog, and local fallback.

## Quick Start
```bash
pip install fastapi uvicorn numpy scipy scikit-learn torch paho-mqtt pytest
python -m pytest tests/ -v
python -m src.ventilation.evaluate
uvicorn src.ventilation.dashboard:create_app --factory --reload
```
