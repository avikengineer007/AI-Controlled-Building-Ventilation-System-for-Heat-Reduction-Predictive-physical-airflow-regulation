"""Tests for Phase 4 & 5: DataLogger, physics calibration, and forecasting."""

from src.ventilation.calibration import DataLogger, LogRow, fit_thermal_params
from src.ventilation.forecasting import evaluate_forecasters_by_day
from src.ventilation.physics import ActuatorCommand, OutdoorConditions, SimParams, TwoZoneSimulator, ZoneState


def _generate_synthetic_logs(days: int = 2, minutes_per_day: int = 90):
    sim = TwoZoneSimulator(params=SimParams())
    rows = []
    t = 0.0
    for d in range(1, days + 1):
        sim.reset(ZoneState(24.0, 50.0, 450.0), ZoneState(24.0, 50.0, 450.0))
        for m in range(minutes_per_day):
            heater = (20.0, 10.0) if 20 <= m < 50 else (0.0, 0.0)
            cmd = ActuatorCommand(60.0, 60.0, 60.0, 60.0) if m >= 40 else ActuatorCommand(15.0, 15.0, 20.0, 20.0)
            out = OutdoorConditions(22.0 + 3.0 * (m / minutes_per_day), 50.0, 420.0, 5.0)
            rows.append(
                LogRow(
                    timestamp_s=t,
                    day=d,
                    z1_temp_c=sim.z1.temp_c,
                    z1_rh_pct=sim.z1.rh_pct,
                    z1_co2_ppm=sim.z1.co2_ppm,
                    z2_temp_c=sim.z2.temp_c,
                    z2_rh_pct=sim.z2.rh_pct,
                    z2_co2_ppm=sim.z2.co2_ppm,
                    out_temp_c=out.temp_c,
                    out_rh_pct=out.rh_pct,
                    out_co2_ppm=out.co2_ppm,
                    solar_w=out.solar_w,
                    heater1_w=heater[0],
                    heater2_w=heater[1],
                    occ1=1 if m < 60 else 0,
                    occ2=0,
                    intake_fan_pct=cmd.intake_fan_pct,
                    exhaust_fan_pct=cmd.exhaust_fan_pct,
                    damper1_deg=cmd.damper1_deg,
                    damper2_deg=cmd.damper2_deg,
                )
            )
            sim.step(60.0, cmd, out, heater_w=heater, occupied=(m < 60, False))
            t += 60.0
    return rows


def test_logger_and_calibration(tmp_path):
    rows = _generate_synthetic_logs(days=1, minutes_per_day=40)
    log_path = tmp_path / "room_log.csv"
    logger = DataLogger(log_path)
    for r in rows:
        logger.log(r)
    loaded = DataLogger.load(log_path)
    assert len(loaded) == len(rows)

    fitted, rmse = fit_thermal_params(loaded)
    assert rmse < 0.25
    assert fitted.zone_capacitance_j_k[0] > 500.0


def test_forecasting_day_split_and_winner():
    rows = _generate_synthetic_logs(days=2, minutes_per_day=80)
    bench = evaluate_forecasters_by_day(rows, train_days=(1,), test_days=(2,))
    assert set(bench.mae_by_model.keys()) == {"persistence", "physics", "gbdt", "lstm"}
    assert bench.winner in bench.mae_by_model
