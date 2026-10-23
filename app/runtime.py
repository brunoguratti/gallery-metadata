"""Runtime settings overrides, editable from the console.

Environment variables stay the defaults; a small allow-list can be overridden at
runtime and is persisted in ``gallery_metadata_prod.settings``. Only settings that
are safe to change while the worker runs are overridable — model names and the
Whisper model still need a restart.
"""

from __future__ import annotations

from typing import Any

from .db import Store

# key -> (type, label). Keep in sync with the console's form.
OVERRIDABLE: dict[str, str] = {
    "auto_tags": "bool",
    "auto_description": "bool",
    "auto_drain": "bool",
    "max_tags": "int",
    "ai_language": "str",
    "tag_match_threshold": "float",
    "summary_ledger": "bool",
    "summary_verify": "bool",
}

_overrides: dict[str, str] = {}


def load(store: Store) -> None:
    global _overrides
    _overrides = store.settings_all()


def overrides() -> dict[str, str]:
    return dict(_overrides)


def _raw(key: str) -> str | None:
    return _overrides.get(key)


def get_str(key: str, default: str) -> str:
    value = _raw(key)
    return value if value not in (None, "") else default


def get_bool(key: str, default: bool) -> bool:
    value = _raw(key)
    if value is None or value == "":
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def get_int(key: str, default: int) -> int:
    try:
        return int(_raw(key) or default)
    except (TypeError, ValueError):
        return default


def get_float(key: str, default: float) -> float:
    try:
        return float(_raw(key) or default)
    except (TypeError, ValueError):
        return default


def set_many(store: Store, values: dict[str, Any]) -> dict[str, str]:
    """Persist and apply the given overrides. Empty values clear the override."""
    for key, value in values.items():
        if key not in OVERRIDABLE:
            raise ValueError(f"setting is not overridable: {key}")
        if value is None or value == "":
            store.setting_delete(key)
            _overrides.pop(key, None)
        else:
            text = "1" if value is True else "0" if value is False else str(value)
            store.setting_put(key, text)
            _overrides[key] = text
    return overrides()
