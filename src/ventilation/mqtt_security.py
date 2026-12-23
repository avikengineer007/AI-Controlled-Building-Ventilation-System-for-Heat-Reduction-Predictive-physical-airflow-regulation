"""MQTT TLS client, command validation, and JSONL audit logging."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import ssl
import time
from typing import Any, Dict, Tuple

import paho.mqtt.client as mqtt


@dataclass
class MQTTConfig:
    host: str
    port: int
    username: str
    password: str
    ca_cert_path: str | None = None
    client_id: str = "ventilation-controller"

    @classmethod
    def from_env(cls) -> "MQTTConfig":
        return cls(
            host=os.environ.get("VENT_MQTT_HOST", "localhost"),
            port=int(os.environ.get("VENT_MQTT_PORT", "8883")),
            username=os.environ.get("VENT_MQTT_USER", ""),
            password=os.environ.get("VENT_MQTT_PASS", ""),
            ca_cert_path=os.environ.get("VENT_MQTT_CA_CERT"),
            client_id=os.environ.get("VENT_MQTT_CLIENT_ID", "ventilation-controller"),
        )


def validate_command_payload(payload: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate incoming actuator command ranges and required fields."""
    required = ("intake_fan_pct", "exhaust_fan_pct", "damper1_deg", "damper2_deg")
    for k in required:
        if k not in payload:
            return False, f"Missing field: {k}"
        if not isinstance(payload[k], (int, float)):
            return False, f"Invalid type for {k}"

    if not (0.0 <= payload["intake_fan_pct"] <= 100.0):
        return False, "intake_fan_pct out of range [0, 100]"
    if not (0.0 <= payload["exhaust_fan_pct"] <= 100.0):
        return False, "exhaust_fan_pct out of range [0, 100]"
    if not (0.0 <= payload["damper1_deg"] <= 90.0):
        return False, "damper1_deg out of range [0, 90]"
    if not (0.0 <= payload["damper2_deg"] <= 90.0):
        return False, "damper2_deg out of range [0, 90]"
    return True, "OK"


class AuditLogger:
    """Append-only JSONL audit log for commands and safety overrides."""

    def __init__(self, path: str | Path = "logs/audit.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, actor: str, action: str, payload: Dict[str, Any], accepted: bool, reason: str) -> None:
        entry = {
            "ts": time.time(),
            "actor": actor,
            "action": action,
            "payload": payload,
            "accepted": accepted,
            "reason": reason,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def build_tls_mqtt_client(cfg: MQTTConfig) -> mqtt.Client:
    """Create a paho-mqtt client configured with TLS and per-device credentials."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cfg.client_id)
    if cfg.username:
        client.username_pw_set(cfg.username, cfg.password)
    if cfg.ca_cert_path:
        client.tls_set(ca_certs=cfg.ca_cert_path, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    else:
        client.tls_set(tls_version=ssl.PROTOCOL_TLS_CLIENT)
    return client
