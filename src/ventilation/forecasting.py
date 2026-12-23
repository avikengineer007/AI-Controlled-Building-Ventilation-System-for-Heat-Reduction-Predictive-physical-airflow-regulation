"""Multi-horizon (10, 20, 30 min) temperature forecasting and model selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import torch
import torch.nn as nn

from .calibration import LogRow
from .physics import ActuatorCommand, OutdoorConditions, SimParams, TwoZoneSimulator, ZoneState


HORIZONS_MIN = (10, 20, 30)


def _build_features(rows: List[LogRow], idx: int) -> np.ndarray:
    r = rows[idx]
    return np.array(
        [
            r.z1_temp_c,
            r.z2_temp_c,
            r.out_temp_c,
            r.out_rh_pct,
            r.solar_w,
            r.heater1_w,
            r.heater2_w,
            float(r.occ1),
            float(r.occ2),
            r.intake_fan_pct,
            r.exhaust_fan_pct,
        ],
        dtype=np.float32,
    )


class PersistenceForecaster:
    """Baseline: predicts future temperature equals current temperature."""

    name = "persistence"

    def fit(self, train_rows: List[LogRow], step_min: int = 1) -> None:
        pass

    def predict(self, row: LogRow) -> Dict[int, float]:
        return {h: row.z1_temp_c for h in HORIZONS_MIN}


class PhysicsForecaster:
    """Rolls forward the calibrated TwoZoneSimulator assuming current conditions hold."""

    name = "physics"

    def __init__(self, params: SimParams | None = None) -> None:
        self.params = params or SimParams()

    def fit(self, train_rows: List[LogRow], step_min: int = 1) -> None:
        pass

    def predict(self, row: LogRow) -> Dict[int, float]:
        sim = TwoZoneSimulator(
            params=self.params,
            z1=ZoneState(row.z1_temp_c, row.z1_rh_pct, row.z1_co2_ppm),
            z2=ZoneState(row.z2_temp_c, row.z2_rh_pct, row.z2_co2_ppm),
        )
        cmd = ActuatorCommand(row.intake_fan_pct, row.exhaust_fan_pct, row.damper1_deg, row.damper2_deg)
        out = OutdoorConditions(row.out_temp_c, row.out_rh_pct, row.out_co2_ppm, row.solar_w)
        preds: Dict[int, float] = {}
        for m in range(1, max(HORIZONS_MIN) + 1):
            z1, _, _ = sim.step(60.0, cmd, out, (row.heater1_w, row.heater2_w), (bool(row.occ1), bool(row.occ2)))
            if m in HORIZONS_MIN:
                preds[m] = z1.temp_c
        return preds


class GBDTForecaster:
    """Gradient Boosted Decision Trees for 10, 20, 30 min horizons."""

    name = "gbdt"

    def __init__(self) -> None:
        self.models: Dict[int, GradientBoostingRegressor] = {}

    def fit(self, train_rows: List[LogRow], step_min: int = 1) -> None:
        for h in HORIZONS_MIN:
            offset = h // step_min
            if len(train_rows) <= offset:
                continue
            X = np.stack([_build_features(train_rows, i) for i in range(len(train_rows) - offset)])
            y = np.array([train_rows[i + offset].z1_temp_c for i in range(len(train_rows) - offset)])
            model = GradientBoostingRegressor(n_estimators=40, max_depth=3, random_state=42)
            model.fit(X, y)
            self.models[h] = model

    def predict(self, row: LogRow) -> Dict[int, float]:
        x = _build_features([row], 0).reshape(1, -1)
        return {h: float(self.models[h].predict(x)[0]) if h in self.models else row.z1_temp_c for h in HORIZONS_MIN}


class _SmallLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(HORIZONS_MIN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMForecaster:
    """Small PyTorch LSTM predicting 10, 20, 30 min horizons."""

    name = "lstm"

    def __init__(self, epochs: int = 15) -> None:
        self.epochs = epochs
        self.net = _SmallLSTM(in_dim=11, hidden=16)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, train_rows: List[LogRow], step_min: int = 1) -> None:
        max_off = max(HORIZONS_MIN) // step_min
        if len(train_rows) <= max_off:
            return
        X_raw = np.stack([_build_features(train_rows, i) for i in range(len(train_rows) - max_off)])
        self.mean = X_raw.mean(axis=0, keepdims=True)
        self.std = X_raw.std(axis=0, keepdims=True) + 1e-5
        X_norm = (X_raw - self.mean) / self.std
        Y = np.stack(
            [
                np.array([train_rows[i + (h // step_min)].z1_temp_c for h in HORIZONS_MIN], dtype=np.float32)
                for i in range(len(train_rows) - max_off)
            ]
        )
        xt = torch.from_numpy(X_norm).unsqueeze(1)
        yt = torch.from_numpy(Y)
        opt = torch.optim.Adam(self.net.parameters(), lr=0.02)
        loss_fn = nn.L1Loss()
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self.net(xt), yt)
            loss.backward()
            opt.step()

    def predict(self, row: LogRow) -> Dict[int, float]:
        if self.mean is None or self.std is None:
            return {h: row.z1_temp_c for h in HORIZONS_MIN}
        x = (_build_features([row], 0).reshape(1, -1) - self.mean) / self.std
        self.net.eval()
        with torch.no_grad():
            y = self.net(torch.from_numpy(x).unsqueeze(1)).squeeze(0).numpy()
        return {h: float(y[idx]) for idx, h in enumerate(HORIZONS_MIN)}


@dataclass
class ForecastBenchmarkResult:
    mae_by_model: Dict[str, Dict[int, float]]
    mean_mae_by_model: Dict[str, float]
    winner: str


def evaluate_forecasters_by_day(
    rows: List[LogRow],
    train_days: Tuple[int, ...],
    test_days: Tuple[int, ...],
    params: SimParams | None = None,
    step_min: int = 1,
) -> ForecastBenchmarkResult:
    """Split by day, train all 4 forecasters, report MAE, and pick simplest winner."""
    train_rows = [r for r in rows if r.day in train_days]
    test_rows = [r for r in rows if r.day in test_days]
    max_off = max(HORIZONS_MIN) // step_min
    if len(test_rows) <= max_off:
        raise ValueError("Not enough test rows for 30-min horizon evaluation.")

    # Order from simplest to most complex so ties/near-ties favor simplicity
    models = [
        PersistenceForecaster(),
        PhysicsForecaster(params=params),
        GBDTForecaster(),
        LSTMForecaster(epochs=15),
    ]
    mae_by_model: Dict[str, Dict[int, float]] = {}
    mean_mae: Dict[str, float] = {}

    for m in models:
        m.fit(train_rows, step_min=step_min)
        errs: Dict[int, List[float]] = {h: [] for h in HORIZONS_MIN}
        for i in range(len(test_rows) - max_off):
            preds = m.predict(test_rows[i])
            for h in HORIZONS_MIN:
                actual = test_rows[i + (h // step_min)].z1_temp_c
                errs[h].append(abs(preds[h] - actual))
        mae_by_model[m.name] = {h: float(np.mean(errs[h])) for h in HORIZONS_MIN}
        mean_mae[m.name] = float(np.mean(list(mae_by_model[m.name].values())))

    # Pick simplest model within 0.05 C of best MAE
    best_val = min(mean_mae.values())
    winner = next(m.name for m in models if mean_mae[m.name] <= best_val + 0.05)
    return ForecastBenchmarkResult(mae_by_model=mae_by_model, mean_mae_by_model=mean_mae, winner=winner)
