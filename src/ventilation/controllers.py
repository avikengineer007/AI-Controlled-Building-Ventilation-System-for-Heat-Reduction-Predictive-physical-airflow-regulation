"""Baseline and fallback ventilation controllers."""

from __future__ import annotations

from dataclasses import dataclass
from .physics import ActuatorCommand, OutdoorConditions, ZoneState, moist_air_enthalpy_kj_kg


@dataclass
class ControllerOutput:
    command: ActuatorCommand
    reason: str


class AlwaysOnController:
    """Baseline: runs fans at constant 100% and dampers open."""

    def compute(self, z1: ZoneState, z2: ZoneState, outdoor: OutdoorConditions, dt_s: float = 60.0) -> ControllerOutput:
        return ControllerOutput(
            command=ActuatorCommand(100.0, 100.0, 90.0, 90.0),
            reason="Always-on baseline: 100% fan, dampers open",
        )


class ThermostatController:
    """Baseline: simple on/off thermostat with hysteresis."""

    def __init__(self, setpoint_c: float = 25.0, deadband_c: float = 0.5) -> None:
        self.setpoint_c = setpoint_c
        self.deadband_c = deadband_c
        self._active = False

    def compute(self, z1: ZoneState, z2: ZoneState, outdoor: OutdoorConditions, dt_s: float = 60.0) -> ControllerOutput:
        t_max = max(z1.temp_c, z2.temp_c)
        if t_max > self.setpoint_c + self.deadband_c:
            self._active = True
        elif t_max < self.setpoint_c - self.deadband_c:
            self._active = False

        if self._active:
            return ControllerOutput(
                command=ActuatorCommand(100.0, 100.0, 90.0, 90.0),
                reason=f"Thermostat ON: maxT={t_max:.1f}C > {self.setpoint_c + self.deadband_c:.1f}C",
            )
        return ControllerOutput(
            command=ActuatorCommand(0.0, 0.0, 0.0, 0.0),
            reason=f"Thermostat OFF: maxT={t_max:.1f}C",
        )


class PIDController:
    """Baseline: discrete PID controller on max zone temperature."""

    def __init__(self, setpoint_c: float = 25.0, kp: float = 25.0, ki: float = 0.05, kd: float = 5.0) -> None:
        self.setpoint_c = setpoint_c
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._integral = 0.0
        self._prev_err = 0.0

    def compute(self, z1: ZoneState, z2: ZoneState, outdoor: OutdoorConditions, dt_s: float = 60.0) -> ControllerOutput:
        t_max = max(z1.temp_c, z2.temp_c)
        err = t_max - self.setpoint_c
        self._integral = max(-50.0, min(50.0, self._integral + err * dt_s))
        deriv = (err - self._prev_err) / max(1e-3, dt_s)
        self._prev_err = err

        u = max(0.0, min(100.0, self.kp * err + self.ki * self._integral + self.kd * deriv))
        d1 = 90.0 if (u > 5.0 and z1.temp_c >= self.setpoint_c - 0.5) else (20.0 if u > 5.0 else 0.0)
        d2 = 90.0 if (u > 5.0 and z2.temp_c >= self.setpoint_c - 0.5) else (20.0 if u > 5.0 else 0.0)
        return ControllerOutput(
            command=ActuatorCommand(u, u, d1, d2),
            reason=f"PID: err={err:+.2f}C -> fan={u:.0f}%",
        )


class RuleBasedFallbackController:
    """Deterministic local fallback when MPC/server/ML is unavailable."""

    def __init__(self, comfort_max_c: float = 26.0, co2_high_ppm: float = 1000.0) -> None:
        self.comfort_max_c = comfort_max_c
        self.co2_high_ppm = co2_high_ppm

    def compute(self, z1: ZoneState, z2: ZoneState, outdoor: OutdoorConditions, dt_s: float = 60.0) -> ControllerOutput:
        co2_max = max(z1.co2_ppm, z2.co2_ppm)
        if co2_max >= self.co2_high_ppm:
            return ControllerOutput(
                command=ActuatorCommand(70.0, 70.0, 90.0, 90.0),
                reason=f"Fallback CO2 purge: CO2={co2_max:.0f}ppm >= {self.co2_high_ppm:.0f}ppm",
            )
        h_out = moist_air_enthalpy_kj_kg(outdoor.temp_c, outdoor.rh_pct)
        h_in = max(
            moist_air_enthalpy_kj_kg(z1.temp_c, z1.rh_pct),
            moist_air_enthalpy_kj_kg(z2.temp_c, z2.rh_pct),
        )
        t_max = max(z1.temp_c, z2.temp_c)
        if t_max > self.comfort_max_c and h_out < h_in:
            return ControllerOutput(
                command=ActuatorCommand(65.0, 65.0, 90.0, 90.0),
                reason=f"Fallback free-cooling: T={t_max:.1f}C, h_out({h_out:.1f}) < h_in({h_in:.1f})",
            )
        return ControllerOutput(
            command=ActuatorCommand(15.0, 15.0, 20.0, 20.0),
            reason="Fallback minimum ventilation",
        )
