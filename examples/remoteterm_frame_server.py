#!/usr/bin/env python3
"""Expose an SPI radio as a MeshCore TCP companion for RemoteTerm

This is the lowest-friction bridge for RemoteTerm:

    MESHCORE_TCP_HOST=127.0.0.1 MESHCORE_TCP_PORT=5000 uv run uvicorn app.main:app

Run this script on the Raspberry Pi with SPI/GPIO access. RemoteTerm then talks
to it through its existing TCP transport while this process owns the radio.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pymc_core import LocalIdentity
from pymc_core.companion import (
    ADV_TYPE_CHAT,
    CompanionFrameServer,
    CompanionRadio,
    NodePrefs,
)
from pymc_core.hardware.sx1262_wrapper import SX1262Radio

logger = logging.getLogger("remoteterm_frame_server")

# You should probably change this
RAK6421_13300X_SLOT1_CONFIG = {
    "bus_id": 0,
    "cs_id": 0,
    "cs_pin": -1,
    "reset_pin": 16,
    "busy_pin": 24,
    "irq_pin": 22,
    "txen_pin": -1,
    "rxen_pin": -1,
    "en_pins": [12, 13],
    "txled_pin": -1,
    "rxled_pin": -1,
    "tx_power": 22,
    "use_dio2_rf": True,
    "use_dio3_tcxo": True,
    "dio3_tcxo_voltage": 1.8,
    "preamble_length": 17,
    "use_gpiod_backend": True,
    "gpio_chip": 0,
}


def _write_identity_seed(path: Path, seed: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(seed.hex() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        logger.debug("Could not chmod identity seed file %s", path)


class PersistentCompanionRadio(CompanionRadio):
    """CompanionRadio that persists mutable companion state for reboot survival."""

    def __init__(self, *args, identity_file: Path, prefs_file: Path, **kwargs) -> None:
        self._identity_file = identity_file
        self._state_file = prefs_file
        super().__init__(*args, **kwargs)
        self._load_remaining_state()
        self.node.node_name = self.prefs.node_name
        self.node.dispatcher.set_default_path_hash_mode(self.prefs.path_hash_mode)
        self._sync_our_node_name_to_handlers()

    def import_private_key(self, key: bytes) -> bool:
        ok = super().import_private_key(key)
        if ok:
            _write_identity_seed(self._identity_file, key)
            self.node.node_name = self.prefs.node_name
            self._sync_our_node_name_to_handlers()
            logger.info("Persisted imported private key to %s", self._identity_file)
        return ok

    @staticmethod
    def _prefs_to_dict(prefs: NodePrefs) -> dict:
        data = {}
        for field in fields(NodePrefs):
            value = getattr(prefs, field.name)
            data[field.name] = value.hex() if isinstance(value, bytes) else value
        return data

    def _channels_to_dicts(self) -> list[dict]:
        records = []
        max_channels = getattr(self.channels, "max_channels", 0)
        for idx in range(max_channels):
            channel = self.channels.get(idx)
            if channel is None:
                continue
            records.append(
                {
                    "idx": idx,
                    "name": channel.name,
                    "secret": channel.secret.hex() if channel.secret else "",
                }
            )
        return records

    def _save_state(self) -> None:
        data = {
            "prefs": self._prefs_to_dict(self.prefs),
            "custom_vars": self.get_custom_vars(),
            "contacts": self.contacts.to_dicts(),
            "channels": self._channels_to_dicts(),
        }
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        try:
            self._state_file.chmod(0o600)
        except OSError:
            logger.debug("Could not chmod state file %s", self._state_file)

    def _save_prefs(self) -> None:
        self._save_state()

    def _load_state_data(self) -> dict:
        if not self._state_file.exists():
            return {}

        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not load state from %s: %s", self._state_file, exc)
            return {}

        if "prefs" not in data:
            # Backward compatibility with the earlier flat prefs-only file.
            return {"prefs": data}
        return data

    def _apply_prefs(self, data: dict) -> None:
        if not isinstance(data, dict):
            return

        int_fields = {
            "adv_type",
            "tx_power_dbm",
            "frequency_hz",
            "bandwidth_hz",
            "spreading_factor",
            "coding_rate",
            "advert_loc_policy",
            "multi_acks",
            "telemetry_mode_base",
            "telemetry_mode_location",
            "telemetry_mode_environment",
            "manual_add_contacts",
            "autoadd_config",
            "client_repeat",
            "path_hash_mode",
        }
        float_fields = {"latitude", "longitude", "rx_delay_base", "airtime_factor"}

        for field in fields(NodePrefs):
            if field.name not in data:
                continue
            value = data[field.name]
            if field.name == "default_scope_key" and isinstance(value, str):
                try:
                    value = bytes.fromhex(value)
                except ValueError:
                    logger.warning("Ignoring invalid default_scope_key in %s", self._state_file)
                    continue
            elif field.name in int_fields:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid integer pref %s=%r", field.name, value)
                    continue
            elif field.name in float_fields:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid float pref %s=%r", field.name, value)
                    continue
            elif field.name in {"node_name", "default_scope_name"}:
                value = str(value)
            try:
                setattr(self.prefs, field.name, value)
            except Exception as exc:
                logger.warning("Ignoring invalid pref %s=%r: %s", field.name, value, exc)

    def _load_prefs(self) -> None:
        self._apply_prefs(self._load_state_data().get("prefs", {}))

    def _load_remaining_state(self) -> None:
        data = self._load_state_data()

        custom_vars = data.get("custom_vars")
        if isinstance(custom_vars, dict):
            self._custom_vars = {
                str(name): str(value) for name, value in custom_vars.items()
            }

        contacts = data.get("contacts")
        if isinstance(contacts, list):
            try:
                self.contacts.load_from_dicts(contacts)
            except Exception as exc:
                logger.warning("Could not load contacts from %s: %s", self._state_file, exc)

        channels = data.get("channels")
        if isinstance(channels, list):
            self.channels.clear()
            for record in channels:
                if not isinstance(record, dict):
                    continue
                try:
                    idx = int(record["idx"])
                    name = str(record.get("name", ""))
                    secret = bytes.fromhex(str(record.get("secret", "")))
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("Ignoring invalid channel record %r: %s", record, exc)
                    continue
                self.set_channel(idx, name, secret)

    def add_update_contact(self, contact) -> bool:
        ok = super().add_update_contact(contact)
        if ok:
            self._save_state()
        return ok

    def remove_contact(self, pub_key: bytes) -> bool:
        ok = super().remove_contact(pub_key)
        if ok:
            self._save_state()
        return ok

    def reset_path(self, pub_key: bytes) -> bool:
        ok = super().reset_path(pub_key)
        if ok:
            self._save_state()
        return ok

    def import_contact(self, packet_data: bytes) -> bool:
        ok = super().import_contact(packet_data)
        if ok:
            self._save_state()
        return ok

    def set_channel(self, idx: int, name: str, secret: bytes) -> bool:
        ok = super().set_channel(idx, name, secret)
        if ok:
            self._save_state()
        return ok

    def remove_channel(self, idx: int) -> bool:
        ok = super().remove_channel(idx)
        if ok:
            self._save_state()
        return ok

    def set_custom_var(self, name: str, value: str) -> bool:
        ok = super().set_custom_var(name, value)
        if ok:
            self._save_state()
        return ok


class PersistentCompanionFrameServer(CompanionFrameServer):
    """Frame server hooks that persist state changes made through protocol commands."""

    async def _persist_contact(self, contact) -> None:
        if hasattr(self.bridge, "_save_state"):
            self.bridge._save_state()

    async def _save_contacts(self) -> None:
        if hasattr(self.bridge, "_save_state"):
            self.bridge._save_state()

    async def _save_channels(self) -> None:
        if hasattr(self.bridge, "_save_state"):
            self.bridge._save_state()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expose a RAK6421/RAK1330x SPI radio as a MeshCore TCP companion."
    )
    parser.add_argument("--host", default="127.0.0.1", help="TCP bind address")
    parser.add_argument("--port", type=int, default=5000, help="TCP companion port")
    parser.add_argument("--node-name", default="RemoteTerm RAK", help="Advertised node name")
    parser.add_argument(
        "--identity-file",
        type=Path,
        default=Path("data/pymc_identity.seed"),
        help="Path to a persistent 32-byte identity seed stored as hex",
    )
    parser.add_argument(
        "--prefs-file",
        type=Path,
        default=Path("data/pymc_prefs.json"),
        help="Path to persistent companion state stored as JSON",
    )
    parser.add_argument(
        "--frequency",
        type=int,
        default=int(os.environ.get("LORA_FREQ", 915075000)),
        help="LoRa frequency in Hz",
    )
    parser.add_argument(
        "--bandwidth",
        type=int,
        default=int(os.environ.get("LORA_BW", 125000)),
        help="LoRa bandwidth in Hz",
    )
    parser.add_argument(
        "--spreading-factor",
        type=int,
        default=int(os.environ.get("LORA_SF", 9)),
        help="LoRa spreading factor",
    )
    parser.add_argument(
        "--coding-rate",
        type=int,
        default=int(os.environ.get("LORA_CR", 5)),
        help="LoRa coding rate denominator, for example 5 for 4/5",
    )
    parser.add_argument(
        "--tx-power",
        type=int,
        default=int(os.environ.get("LORA_POWER", 22)),
        help="TX power in dBm",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("PYMC_LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def _load_or_create_identity(path: Path) -> LocalIdentity:
    if path.exists():
        seed = bytes.fromhex(path.read_text(encoding="utf-8").strip())
        return LocalIdentity(seed=seed)

    seed = os.urandom(32)
    _write_identity_seed(path, seed)
    return LocalIdentity(seed=seed)


async def _serve(args: argparse.Namespace) -> None:
    identity = _load_or_create_identity(args.identity_file)
    radio_config = {
        **RAK6421_13300X_SLOT1_CONFIG,
        "frequency": args.frequency,
        "bandwidth": args.bandwidth,
        "spreading_factor": args.spreading_factor,
        "coding_rate": args.coding_rate,
        "tx_power": args.tx_power,
    }

    radio = SX1262Radio(**radio_config)
    companion = PersistentCompanionRadio(
        radio,
        identity,
        node_name=args.node_name,
        adv_type=ADV_TYPE_CHAT,
        radio_config=radio_config,
        identity_file=args.identity_file,
        prefs_file=args.prefs_file,
    )
    server = PersistentCompanionFrameServer(
        bridge=companion,
        companion_hash=f"{identity.get_public_key()[0]:02x}",
        bind_address=args.host,
        port=args.port,
        device_model="PyMC Frameserver",
        device_version="",
        client_idle_timeout_sec=None,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        ok = radio.begin()
        if ok is False:
            raise RuntimeError("RAK SX1262 radio begin() returned False")
        await companion.start()
        await server.start()
        logger.info(
            "RemoteTerm bridge ready on %s:%d as %s (%s)",
            args.host,
            args.port,
            args.node_name,
            identity.get_public_key().hex(),
        )
        await stop_event.wait()
    finally:
        await server.stop()
        await companion.stop()
        if hasattr(radio, "cleanup"):
            radio.cleanup()
        else:
            radio.sleep()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
