"""Two-zone thermal, humidity, CO2, and airflow physics simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Tuple


def saturation_vapor_pressure_hpa(temp_c: float) -> float:
    """Magnus-Tetens saturation vapor pressure in hPa."""
    return 6.112 * math.exp((17.67 * temp_c) / (temp_c + 243.5))


def humidity_ratio(temp_c: float, rh_pct: float, pressure_hpa: float = 1013.25) -> float:
    """Humidity ratio (kg water / kg dry air)."""
    rh_clamped = max(0.0, min(100.0, rh_pct)) / 100.0
    p_ws = saturation_vapor_pressure_hpa(temp_c)
    p_w = min(rh_clamped * p_ws, pressure_hpa * 0.99)
    return 0.62198 * p_w / (pressure_hpa - p_w)


def moist_air_enthalpy_kj_kg(temp_c: float, rh_pct: float) -> float:
    """Specific enthalpy of moist air in kJ/kg dry air."""
    w = humidity_ratio(temp_c, rh_pct)
    return 1.006 * temp_c + w * (2501.0 + 1.86 * temp_c)


@dataclass
class ZoneState:
    temp_c: float = 24.0
    rh_pct: float = 50.0
    co2_ppm: float = 450.0


@dataclass
class OutdoorConditions:
    temp_c: float = 28.0
    rh_pct: float = 60.0
    co2_ppm: float = 420.0
    solar_w: float = 0.0


@dataclass
class ActuatorCommand:
    intake_fan_pct: float = 0.0   # 0..100
    exhaust_fan_pct: float = 0.0  # 0..100
    damper1_deg: float = 0.0      # 0..90
    damper2_deg: float = 0.0      # 0..90


@dataclass
class SimParams:
    """Physical parameters for the two-zone insulated model room."""
    zone_capacitance_j_k: Tuple[float, float] = (3200.0, 3200.0)
    ua_wall_w_k: Tuple[float, float] = (1.8, 1.8)
    ua_interzone_w_k: float = 2.5
    max_airflow_m3_s: float = 0.035
    air_density_kg_m3: float = 1.2
    air_cp_j_kg_k: float = 1005.0
    zone_volume_m3: Tuple[float, float] = (0.25, 0.25)
    occupancy_heat_w: float = 12.0
    occupancy_co2_ppm_s: float = 0.35
    occupancy_moisture_rh_s: float = 0.002
    fan_rated_power_w: float = 4.8  # 12V * 0.4A per fan at 100%
    fan_idle_power_w: float = 0.3


@dataclass
class TwoZoneSimulator:
    """Discrete-time two-zone thermal, humidity, and CO2 simulator."""
    params: SimParams = field(default_factory=SimParams)
    z1: ZoneState = field(default_factory=ZoneState)
    z2: ZoneState = field(default_factory=ZoneState)
    total_energy_wh: float = 0.0

    def reset(
        self,
        z1: ZoneState | None = None,
        z2: ZoneState | None = None,
    ) -> None:
        self.z1 = z1 if z1 is not None else ZoneState()
        self.z2 = z2 if z2 is not None else ZoneState()
        self.total_energy_wh = 0.0

    def fan_power_w(self, cmd: ActuatorCommand) -> float:
        """Cubic affinity-law fan power + idle electronics draw."""
        p1 = self.params.fan_rated_power_w * (max(0.0, cmd.intake_fan_pct) / 100.0) ** 3
        p2 = self.params.fan_rated_power_w * (max(0.0, cmd.exhaust_fan_pct) / 100.0) ** 3
        idle = self.params.fan_idle_power_w if (cmd.intake_fan_pct > 0 or cmd.exhaust_fan_pct > 0) else 0.0
        return p1 + p2 + idle

    def step(
        self,
        dt_s: float,
        cmd: ActuatorCommand,
        outdoor: OutdoorConditions,
        heater_w: Tuple[float, float] = (0.0, 0.0),
        occupied: Tuple[bool, bool] = (False, False),
    ) -> Tuple[ZoneState, ZoneState, float]:
        """Advance simulation by dt_s seconds. Returns (z1, z2, step_energy_wh)."""
        p = self.params
        fan_eff = 0.5 * (max(0.0, min(100.0, cmd.intake_fan_pct)) + max(0.0, min(100.0, cmd.exhaust_fan_pct))) / 100.0
        d1_frac = max(0.0, min(90.0, cmd.damper1_deg)) / 90.0
        d2_frac = max(0.0, min(90.0, cmd.damper2_deg)) / 90.0

        # Airflow per zone (m3/s), minimum infiltration even when fans off
        m_dot_1 = p.air_density_kg_m3 * (0.0005 + p.max_airflow_m3_s * 0.5 * fan_eff * (0.15 + 0.85 * d1_frac))
        m_dot_2 = p.air_density_kg_m3 * (0.0005 + p.max_airflow_m3_s * 0.5 * fan_eff * (0.15 + 0.85 * d2_frac))

        # Heat balance (Watts)
        q_inter = p.ua_interzone_w_k * (self.z2.temp_c - self.z1.temp_c)
        q_occ_1 = p.occupancy_heat_w if occupied[0] else 0.0
        q_occ_2 = p.occupancy_heat_w if occupied[1] else 0.0

        q1 = (
            heater_w[0]
            + 0.5 * outdoor.solar_w
            + q_occ_1
            + p.ua_wall_w_k[0] * (outdoor.temp_c - self.z1.temp_c)
            + q_inter
            + m_dot_1 * p.air_cp_j_kg_k * (outdoor.temp_c - self.z1.temp_c)
        )
        q2 = (
            heater_w[1]
            + 0.5 * outdoor.solar_w
            + q_occ_2
            + p.ua_wall_w_k[1] * (outdoor.temp_c - self.z2.temp_c)
            - q_inter
            + m_dot_2 * p.air_cp_j_kg_k * (outdoor.temp_c - self.z2.temp_c)
        )

        self.z1.temp_c += (q1 * dt_s) / p.zone_capacitance_j_k[0]
        self.z2.temp_c += (q2 * dt_s) / p.zone_capacitance_j_k[1]

        # Air exchange rate (1/s)
        ach_1 = m_dot_1 / (p.air_density_kg_m3 * p.zone_volume_m3[0])
        ach_2 = m_dot_2 / (p.air_density_kg_m3 * p.zone_volume_m3[1])

        # Humidity & CO2
        self.z1.rh_pct = max(5.0, min(98.0, self.z1.rh_pct + dt_s * (ach_1 * (outdoor.rh_pct - self.z1.rh_pct) + (p.occupancy_moisture_rh_s if occupied[0] else 0.0))))
        self.z2.rh_pct = max(5.0, min(98.0, self.z2.rh_pct + dt_s * (ach_2 * (outdoor.rh_pct - self.z2.rh_pct) + (p.occupancy_moisture_rh_s if occupied[1] else 0.0))))

        self.z1.co2_ppm = max(350.0, self.z1.co2_ppm + dt_s * (ach_1 * (outdoor.co2_ppm - self.z1.co2_ppm) + (p.occupancy_co2_ppm_s if occupied[0] else 0.0)))
        self.z2.co2_ppm = max(350.0, self.z2.co2_ppm + dt_s * (ach_2 * (outdoor.co2_ppm - self.z2.co2_ppm) + (p.occupancy_co2_ppm_s if occupied[1] else 0.0)))

        step_wh = self.fan_power_w(cmd) * (dt_s / 3600.0)
        self.total_energy_wh += step_wh
        return ZoneState(self.z1.temp_c, self.z1.rh_pct, self.z1.co2_ppm), ZoneState(self.z2.temp_c, self.z2.rh_pct, self.z2.co2_ppm), step_wh
