"""Tests for Phase 3 & 5: SafetyLayer and MPCController."""

from src.ventilation.physics import ActuatorCommand, OutdoorConditions, ZoneState
from src.ventilation.safety import SafetyInputs, SafetyLayer
from src.ventilation.mpc import MPCController


def test_safety_smoke_alarm_overrides_everything():
    safety = SafetyLayer()
    res = safety.apply(
        ActuatorCommand(100, 100, 90, 90),
        ZoneState(28.0, 50.0, 600.0),
        ZoneState(28.0, 50.0, 600.0),
        OutdoorConditions(22.0, 45.0),
        SafetyInputs(smoke_alarm=True),
    )
    assert res.overridden is True
    assert res.command.intake_fan_pct == 0.0
    assert res.command.damper1_deg == 0.0


def test_safety_co2_ceiling_and_rate_limit():
    safety = SafetyLayer()
    res = safety.apply(
        ActuatorCommand(10, 10, 10, 10),
        ZoneState(24.0, 50.0, 1350.0),
        ZoneState(24.0, 50.0, 500.0),
        OutdoorConditions(30.0, 70.0),
        SafetyInputs(),
    )
    assert res.overridden is True
    assert res.command.intake_fan_pct > 10.0  # rate-limited ramp up toward purge


def test_mpc_blocks_hot_humid_outdoor_air_when_co2_ok():
    mpc = MPCController()
    z1 = ZoneState(26.5, 50.0, 500.0)
    z2 = ZoneState(26.0, 50.0, 500.0)
    hot_humid_out = [OutdoorConditions(33.0, 80.0, 420.0) for _ in range(10)]
    out = mpc.compute(z1, z2, hot_humid_out)
    assert out.command.intake_fan_pct <= 15.0
    assert "enthalpy block" in out.reason.lower()
