"""Deterministic safety layer that can override any ML/MPC/baseline command."""

from __future__ import annotations

from dataclasses import dataclass
from .physics import ActuatorCommand, OutdoorConditions, ZoneState
from .controllers import RuleBasedFallbackController


@dataclass
class SafetyConfig:
    min_fan_pct: float = 10.0
    max_fan_pct: float = 100.0
    min_damper_deg: float = 10.0
    max_damper_deg: float = 90.0
    max_fan_rate_pct_per_step: float = 35.0
    max_damper_rate_deg_per_step: float = 30.0
    co2_ceiling_ppm: float = 1200.0
    co2_purge_fan_pct: float = 85.0


@dataclass
class SafetyInputs:
    smoke_alarm: bool = False
    manual_override: bool = False
    manual_command: ActuatorCommand | None = None
    sensor_fault: bool = False
    model_or_network_fault: bool = False


@dataclass
class SafetyResult:
    command: ActuatorCommand
    overridden: bool
    reason: str


class SafetyLayer:
    """Deterministic safety envelope enforcing hard physical and IAQ limits."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.cfg = config or SafetyConfig()
        self._prev_cmd = ActuatorCommand(
            self.cfg.min_fan_pct,
            self.cfg.min_fan_pct,
            self.cfg.min_damper_deg,
            self.cfg.min_damper_deg,
        )
        self._fallback = RuleBasedFallbackController()

    def _rate_limit(self, target: float, prev: float, max_delta: float) -> float:
        delta = target - prev
        if delta > max_delta:
            return prev + max_delta
        if delta < -max_delta:
            return prev - max_delta
        return target

    def apply(
        self,
        proposed: ActuatorCommand,
        z1: ZoneState,
        z2: ZoneState,
        outdoor: OutdoorConditions,
        safety_in: SafetyInputs,
    ) -> SafetyResult:
        # 1. Smoke/fire emergency stop overrides everything immediately (no rate limit)
        if safety_in.smoke_alarm:
            stop_cmd = ActuatorCommand(0.0, 0.0, 0.0, 0.0)
            self._prev_cmd = stop_cmd
            return SafetyResult(stop_cmd, True, "SAFETY OVERRIDE: Smoke/fire alarm active -> fans/dampers closed")

        # 2. Manual override
        if safety_in.manual_override and safety_in.manual_command is not None:
            cmd = ActuatorCommand(
                max(0.0, min(self.cfg.max_fan_pct, safety_in.manual_command.intake_fan_pct)),
                max(0.0, min(self.cfg.max_fan_pct, safety_in.manual_command.exhaust_fan_pct)),
                max(0.0, min(self.cfg.max_damper_deg, safety_in.manual_command.damper1_deg)),
                max(0.0, min(self.cfg.max_damper_deg, safety_in.manual_command.damper2_deg)),
            )
            self._prev_cmd = cmd
            return SafetyResult(cmd, True, "MANUAL OVERRIDE active")

        overridden = False
        reasons = []

        # 3. Sensor / model / network failure -> deterministic rule-based fallback
        if safety_in.sensor_fault or safety_in.model_or_network_fault:
            if safety_in.sensor_fault:
                cmd = ActuatorCommand(50.0, 50.0, 60.0, 60.0)
                reasons.append("Sensor fault -> safe 50% ventilation")
            else:
                fb = self._fallback.compute(z1, z2, outdoor)
                cmd = fb.command
                reasons.append(f"Model/network fault -> {fb.reason}")
            overridden = True
        else:
            cmd = ActuatorCommand(
                proposed.intake_fan_pct,
                proposed.exhaust_fan_pct,
                proposed.damper1_deg,
                proposed.damper2_deg,
            )

        # 4. CO2 ceiling enforcement
        co2_max = max(z1.co2_ppm, z2.co2_ppm)
        if not safety_in.sensor_fault and co2_max >= self.cfg.co2_ceiling_ppm:
            cmd.intake_fan_pct = max(cmd.intake_fan_pct, self.cfg.co2_purge_fan_pct)
            cmd.exhaust_fan_pct = max(cmd.exhaust_fan_pct, self.cfg.co2_purge_fan_pct)
            cmd.damper1_deg = max(cmd.damper1_deg, 75.0)
            cmd.damper2_deg = max(cmd.damper2_deg, 75.0)
            overridden = True
            reasons.append(f"CO2 ceiling ({co2_max:.0f} >= {self.cfg.co2_ceiling_ppm:.0f} ppm)")

        # 5. Actuator bounds & minimum ventilation
        cmd.intake_fan_pct = max(self.cfg.min_fan_pct, min(self.cfg.max_fan_pct, cmd.intake_fan_pct))
        cmd.exhaust_fan_pct = max(self.cfg.min_fan_pct, min(self.cfg.max_fan_pct, cmd.exhaust_fan_pct))
        cmd.damper1_deg = max(self.cfg.min_damper_deg, min(self.cfg.max_damper_deg, cmd.damper1_deg))
        cmd.damper2_deg = max(self.cfg.min_damper_deg, min(self.cfg.max_damper_deg, cmd.damper2_deg))

        # 6. Rate limiting to protect actuators
        cmd.intake_fan_pct = self._rate_limit(cmd.intake_fan_pct, self._prev_cmd.intake_fan_pct, self.cfg.max_fan_rate_pct_per_step)
        cmd.exhaust_fan_pct = self._rate_limit(cmd.exhaust_fan_pct, self._prev_cmd.exhaust_fan_pct, self.cfg.max_fan_rate_pct_per_step)
        cmd.damper1_deg = self._rate_limit(cmd.damper1_deg, self._prev_cmd.damper1_deg, self.cfg.max_damper_rate_deg_per_step)
        cmd.damper2_deg = self._rate_limit(cmd.damper2_deg, self._prev_cmd.damper2_deg, self.cfg.max_damper_rate_deg_per_step)

        self._prev_cmd = cmd
        reason_str = "; ".join(reasons) if reasons else "Within safety envelope"
        return SafetyResult(cmd, overridden, reason_str)
