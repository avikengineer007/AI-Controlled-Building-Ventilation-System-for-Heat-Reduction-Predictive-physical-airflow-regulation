"""Tests for Phase 2: TwoZoneSimulator, psychrometrics, and baseline controllers."""

from src.ventilation.physics import (
    ActuatorCommand,
    OutdoorConditions,
    TwoZoneSimulator,
    ZoneState,
    moist_air_enthalpy_kj_kg,
)
from src.ventilation.controllers import (
    AlwaysOnController,
    PIDController,
    RuleBasedFallbackController,
    ThermostatController,
)


def test_enthalpy_increases_with_temp_and_humidity():
    h_cool_dry = moist_air_enthalpy_kj_kg(22.0, 40.0)
    h_hot_humid = moist_air_enthalpy_kj_kg(32.0, 75.0)
    assert h_hot_humid > h_cool_dry


def test_simulator_heats_up_with_heater_and_cools_with_ventilation():
    sim = TwoZoneSimulator()
    outdoor_cool = OutdoorConditions(temp_c=20.0, rh_pct=45.0, co2_ppm=420.0)
    # Heat up with fans off
    for _ in range(10):
        sim.step(60.0, ActuatorCommand(0, 0, 0, 0), outdoor_cool, heater_w=(25.0, 10.0))
    t_heated = sim.z1.temp_c
    assert t_heated > 24.0

    # Cool down with fans on and heater off
    for _ in range(10):
        sim.step(60.0, ActuatorCommand(100, 100, 90, 90), outdoor_cool, heater_w=(0.0, 0.0))
    assert sim.z1.temp_c < t_heated


def test_baselines_produce_valid_commands():
    z1 = ZoneState(temp_c=27.0, rh_pct=55.0, co2_ppm=800.0)
    z2 = ZoneState(temp_c=26.0, rh_pct=55.0, co2_ppm=750.0)
    out = OutdoorConditions(temp_c=22.0, rh_pct=45.0, co2_ppm=420.0)

    for ctrl in [AlwaysOnController(), ThermostatController(), PIDController(), RuleBasedFallbackController()]:
        res = ctrl.compute(z1, z2, out)
        assert 0.0 <= res.command.intake_fan_pct <= 100.0
        assert 0.0 <= res.command.exhaust_fan_pct <= 100.0
        assert 0.0 <= res.command.damper1_deg <= 90.0
        assert 0.0 <= res.command.damper2_deg <= 90.0
        assert len(res.reason) > 0
