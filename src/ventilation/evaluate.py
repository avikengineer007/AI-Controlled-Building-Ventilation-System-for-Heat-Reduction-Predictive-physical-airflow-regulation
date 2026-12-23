"""Evaluation harness comparing Always-On, Thermostat, PID, and MPC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from .controllers import AlwaysOnController, PIDController, ThermostatController
from .mpc import MPCController
from .physics import OutdoorConditions, TwoZoneSimulator, ZoneState
from .safety import SafetyInputs, SafetyLayer


@dataclass
class EvalMetrics:
    controller: str
    peak_temp_c: float
    minutes_outside_comfort: float
    energy_wh: float
    co2_compliance_pct: float
    actuator_switching_pct: float


def run_profile(controller_name: str, seed: int = 0) -> EvalMetrics:
    rng = np.random.default_rng(seed)
    sim = TwoZoneSimulator()
    sim.reset(ZoneState(23.5, 50.0, 450.0), ZoneState(23.5, 50.0, 450.0))
    safety = SafetyLayer()

    if controller_name == "always_on":
        ctrl = AlwaysOnController()
    elif controller_name == "thermostat":
        ctrl = ThermostatController(setpoint_c=25.0, deadband_c=0.5)
    elif controller_name == "pid":
        ctrl = PIDController(setpoint_c=25.0)
    elif controller_name == "mpc":
        ctrl = MPCController()
    else:
        raise ValueError(f"Unknown controller: {controller_name}")

    minutes = 120
    peak_t = -999.0
    outside_comfort = 0.0
    co2_ok_steps = 0
    switching = 0.0
    prev_fan = 15.0

    for m in range(minutes):
        # Synthetic heat profile: midday heat pulse + occupancy
        out_t = 21.0 + 4.0 * np.sin(np.pi * m / minutes) + float(rng.normal(0.0, 0.2))
        outdoor = OutdoorConditions(temp_c=out_t, rh_pct=48.0, co2_ppm=420.0, solar_w=6.0 if 25 <= m <= 85 else 0.0)
        heater = (18.0, 12.0) if 30 <= m <= 75 else (0.0, 0.0)
        occ = (20 <= m <= 90, 20 <= m <= 60)

        if controller_name == "mpc":
            forecast = [
                OutdoorConditions(
                    temp_c=21.0 + 4.0 * np.sin(np.pi * min(minutes, m + k) / minutes),
                    rh_pct=48.0,
                    co2_ppm=420.0,
                    solar_w=6.0 if 25 <= (m + k) <= 85 else 0.0,
                )
                for k in range(10)
            ]
            h_fcast = [(18.0, 12.0) if 30 <= (m + k) <= 75 else (0.0, 0.0) for k in range(10)]
            out_cmd = ctrl.compute(sim.z1, sim.z2, forecast, h_fcast)
        else:
            out_cmd = ctrl.compute(sim.z1, sim.z2, outdoor, dt_s=60.0)

        safe = safety.apply(out_cmd.command, sim.z1, sim.z2, outdoor, SafetyInputs())
        z1, z2, _ = sim.step(60.0, safe.command, outdoor, heater_w=heater, occupied=occ)

        t_max = max(z1.temp_c, z2.temp_c)
        peak_t = max(peak_t, t_max)
        if t_max > 25.5 or min(z1.temp_c, z2.temp_c) < 21.0:
            outside_comfort += 1.0
        if max(z1.co2_ppm, z2.co2_ppm) <= 1000.0:
            co2_ok_steps += 1
        switching += abs(safe.command.intake_fan_pct - prev_fan)
        prev_fan = safe.command.intake_fan_pct

    return EvalMetrics(
        controller=controller_name,
        peak_temp_c=peak_t,
        minutes_outside_comfort=outside_comfort,
        energy_wh=sim.total_energy_wh,
        co2_compliance_pct=100.0 * co2_ok_steps / minutes,
        actuator_switching_pct=switching,
    )


def run_benchmark(repeats: int = 3) -> Dict[str, EvalMetrics]:
    results: Dict[str, EvalMetrics] = {}
    for name in ("always_on", "thermostat", "pid", "mpc"):
        runs: List[EvalMetrics] = [run_profile(name, seed=i) for i in range(repeats)]
        results[name] = EvalMetrics(
            controller=name,
            peak_temp_c=float(np.mean([r.peak_temp_c for r in runs])),
            minutes_outside_comfort=float(np.mean([r.minutes_outside_comfort for r in runs])),
            energy_wh=float(np.mean([r.energy_wh for r in runs])),
            co2_compliance_pct=float(np.mean([r.co2_compliance_pct for r in runs])),
            actuator_switching_pct=float(np.mean([r.actuator_switching_pct for r in runs])),
        )
    return results


if __name__ == "__main__":
    summary = run_benchmark(repeats=3)
    print("Controller | Peak T (C) | Out-of-Comfort (min) | Energy (Wh) | CO2 OK (%) | Switching")
    for k, v in summary.items():
        print(
            f"{k:10s} | {v.peak_temp_c:10.2f} | {v.minutes_outside_comfort:20.1f} | "
            f"{v.energy_wh:11.2f} | {v.co2_compliance_pct:10.1f} | {v.actuator_switching_pct:9.1f}"
        )
