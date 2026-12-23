"""Constrained Model Predictive Controller (MPC) for two-zone ventilation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .controllers import ControllerOutput
from .physics import (
    ActuatorCommand,
    OutdoorConditions,
    SimParams,
    TwoZoneSimulator,
    ZoneState,
    moist_air_enthalpy_kj_kg,
)


@dataclass
class MPCConfig:
    comfort_min_c: float = 21.0
    comfort_max_c: float = 25.5
    co2_target_ppm: float = 950.0
    horizon_steps: int = 10
    dt_s: float = 60.0
    w_comfort: float = 10.0
    w_energy: float = 1.5
    w_wear: float = 0.02
    w_co2: float = 0.05


class MPCController:
    """Finite-horizon MPC balancing comfort, fan energy, actuator wear, and enthalpy."""

    def __init__(self, params: SimParams | None = None, config: MPCConfig | None = None) -> None:
        self.params = params or SimParams()
        self.cfg = config or MPCConfig()
        self._prev_cmd = ActuatorCommand(15.0, 15.0, 20.0, 20.0)

    def _candidate_commands(self, co2_high: bool, free_cooling_ok: bool) -> List[ActuatorCommand]:
        if co2_high:
            return [
                ActuatorCommand(65.0, 65.0, 90.0, 90.0),
                ActuatorCommand(85.0, 85.0, 90.0, 90.0),
            ]
        if not free_cooling_ok:
            # Do not pull in hot/humid outdoor air for cooling
            return [
                ActuatorCommand(10.0, 10.0, 10.0, 10.0),
                ActuatorCommand(15.0, 15.0, 20.0, 20.0),
            ]
        return [
            ActuatorCommand(10.0, 10.0, 15.0, 15.0),
            ActuatorCommand(30.0, 30.0, 45.0, 45.0),
            ActuatorCommand(55.0, 55.0, 75.0, 75.0),
            ActuatorCommand(80.0, 80.0, 90.0, 90.0),
            ActuatorCommand(100.0, 100.0, 90.0, 90.0),
        ]

    def compute(
        self,
        z1: ZoneState,
        z2: ZoneState,
        outdoor_forecast: List[OutdoorConditions],
        heater_forecast_w: List[Tuple[float, float]] | None = None,
    ) -> ControllerOutput:
        h_out = moist_air_enthalpy_kj_kg(outdoor_forecast[0].temp_c, outdoor_forecast[0].rh_pct)
        h_in = max(moist_air_enthalpy_kj_kg(z1.temp_c, z1.rh_pct), moist_air_enthalpy_kj_kg(z2.temp_c, z2.rh_pct))
        free_cooling_ok = h_out < h_in
        co2_high = max(z1.co2_ppm, z2.co2_ppm) >= self.cfg.co2_target_ppm

        candidates = self._candidate_commands(co2_high=co2_high, free_cooling_ok=free_cooling_ok)
        best_cmd = candidates[0]
        best_cost = float("inf")

        steps = min(self.cfg.horizon_steps, len(outdoor_forecast))
        for cmd in candidates:
            sim = TwoZoneSimulator(
                params=self.params,
                z1=ZoneState(z1.temp_c, z1.rh_pct, z1.co2_ppm),
                z2=ZoneState(z2.temp_c, z2.rh_pct, z2.co2_ppm),
            )
            cost = self.cfg.w_wear * (
                abs(cmd.intake_fan_pct - self._prev_cmd.intake_fan_pct)
                + abs(cmd.damper1_deg - self._prev_cmd.damper1_deg)
            )
            for k in range(steps):
                hw = heater_forecast_w[k] if heater_forecast_w and k < len(heater_forecast_w) else (0.0, 0.0)
                s1, s2, wh = sim.step(self.cfg.dt_s, cmd, outdoor_forecast[k], heater_w=hw)
                for s in (s1, s2):
                    if s.temp_c > self.cfg.comfort_max_c:
                        cost += self.cfg.w_comfort * (s.temp_c - self.cfg.comfort_max_c) ** 2
                    elif s.temp_c < self.cfg.comfort_min_c:
                        cost += 0.5 * self.cfg.w_comfort * (self.cfg.comfort_min_c - s.temp_c) ** 2
                    if s.co2_ppm > self.cfg.co2_target_ppm:
                        cost += self.cfg.w_co2 * (s.co2_ppm - self.cfg.co2_target_ppm)
                cost += self.cfg.w_energy * wh

            if cost < best_cost:
                best_cost = cost
                best_cmd = cmd

        self._prev_cmd = best_cmd
        if co2_high:
            reason = f"MPC CO2 purge (CO2={max(z1.co2_ppm, z2.co2_ppm):.0f}ppm)"
        elif not free_cooling_ok:
            reason = f"MPC enthalpy block: h_out({h_out:.1f}) >= h_in({h_in:.1f})"
        else:
            reason = f"MPC optimal: fan={best_cmd.intake_fan_pct:.0f}%, cost={best_cost:.2f}"
        return ControllerOutput(command=best_cmd, reason=reason)
