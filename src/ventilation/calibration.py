"""Data logging (CSV) and physics parameter calibration from logged data."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import numpy as np
from scipy.optimize import least_squares

from .physics import ActuatorCommand, OutdoorConditions, SimParams, TwoZoneSimulator, ZoneState


@dataclass
class LogRow:
    timestamp_s: float
    day: int
    z1_temp_c: float
    z1_rh_pct: float
    z1_co2_ppm: float
    z2_temp_c: float
    z2_rh_pct: float
    z2_co2_ppm: float
    out_temp_c: float
    out_rh_pct: float
    out_co2_ppm: float
    solar_w: float
    heater1_w: float
    heater2_w: float
    occ1: int
    occ2: int
    intake_fan_pct: float
    exhaust_fan_pct: float
    damper1_deg: float
    damper2_deg: float


class DataLogger:
    """Append-only CSV logger for real or synthetic room telemetry."""

    FIELDNAMES = [f.name for f in LogRow.__dataclass_fields__.values()]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log(self, row: LogRow) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(row.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> List[LogRow]:
        rows: List[LogRow] = []
        with Path(path).open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(
                    LogRow(
                        timestamp_s=float(r["timestamp_s"]),
                        day=int(r["day"]),
                        z1_temp_c=float(r["z1_temp_c"]),
                        z1_rh_pct=float(r["z1_rh_pct"]),
                        z1_co2_ppm=float(r["z1_co2_ppm"]),
                        z2_temp_c=float(r["z2_temp_c"]),
                        z2_rh_pct=float(r["z2_rh_pct"]),
                        z2_co2_ppm=float(r["z2_co2_ppm"]),
                        out_temp_c=float(r["out_temp_c"]),
                        out_rh_pct=float(r["out_rh_pct"]),
                        out_co2_ppm=float(r["out_co2_ppm"]),
                        solar_w=float(r["solar_w"]),
                        heater1_w=float(r["heater1_w"]),
                        heater2_w=float(r["heater2_w"]),
                        occ1=int(r["occ1"]),
                        occ2=int(r["occ2"]),
                        intake_fan_pct=float(r["intake_fan_pct"]),
                        exhaust_fan_pct=float(r["exhaust_fan_pct"]),
                        damper1_deg=float(r["damper1_deg"]),
                        damper2_deg=float(r["damper2_deg"]),
                    )
                )
        return rows


def fit_thermal_params(rows: List[LogRow]) -> Tuple[SimParams, float]:
    """Fit zone thermal capacitance, wall UA, interzone UA, and max airflow to logged data."""
    if len(rows) < 5:
        raise ValueError("Need at least 5 logged rows to fit thermal parameters.")

    def residuals(theta: np.ndarray) -> np.ndarray:
        c1, c2, ua1, ua2, ua_int, max_flow = theta
        params = SimParams(
            zone_capacitance_j_k=(c1, c2),
            ua_wall_w_k=(ua1, ua2),
            ua_interzone_w_k=ua_int,
            max_airflow_m3_s=max_flow,
        )
        sim = TwoZoneSimulator(
            params=params,
            z1=ZoneState(rows[0].z1_temp_c, rows[0].z1_rh_pct, rows[0].z1_co2_ppm),
            z2=ZoneState(rows[0].z2_temp_c, rows[0].z2_rh_pct, rows[0].z2_co2_ppm),
        )
        errs = []
        for i in range(1, len(rows)):
            dt = max(1.0, rows[i].timestamp_s - rows[i - 1].timestamp_s)
            prev = rows[i - 1]
            cmd = ActuatorCommand(prev.intake_fan_pct, prev.exhaust_fan_pct, prev.damper1_deg, prev.damper2_deg)
            out = OutdoorConditions(prev.out_temp_c, prev.out_rh_pct, prev.out_co2_ppm, prev.solar_w)
            z1_p, z2_p, _ = sim.step(dt, cmd, out, (prev.heater1_w, prev.heater2_w), (bool(prev.occ1), bool(prev.occ2)))
            errs.append(z1_p.temp_c - rows[i].z1_temp_c)
            errs.append(z2_p.temp_c - rows[i].z2_temp_c)
        return np.array(errs, dtype=float)

    x0 = np.array([3000.0, 3000.0, 1.5, 1.5, 2.0, 0.03], dtype=float)
    bounds = ([500.0, 500.0, 0.1, 0.1, 0.1, 0.005], [20000.0, 20000.0, 20.0, 20.0, 20.0, 0.2])
    res = least_squares(residuals, x0, bounds=bounds, max_nfev=80)
    c1, c2, ua1, ua2, ua_int, max_flow = res.x
    fitted = SimParams(
        zone_capacitance_j_k=(float(c1), float(c2)),
        ua_wall_w_k=(float(ua1), float(ua2)),
        ua_interzone_w_k=float(ua_int),
        max_airflow_m3_s=float(max_flow),
    )
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return fitted, rmse
