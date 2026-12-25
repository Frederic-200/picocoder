"""The models the user chose for each job, saved for all projects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

JOBS = ("talk", "plan", "code")
SETTINGS_FILE = Path.home() / ".picocoder" / "settings.json"


def _read(path: Path) -> dict[str, Any]:
    """The saved settings. Raises ValueError when the file is damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(data, dict) or not isinstance(data.get("models", {}), dict):
        raise ValueError("not a settings file")
    return data


def load_models(path: Path) -> tuple[dict[str, str], str]:
    """(job -> model, warning). Unknown jobs and wrong values are left out."""
    try:
        models = _read(path).get("models", {})
    except ValueError as exc:
        return {}, f"Ignoring {path}: {exc}. The default models are used."
    return {job: models[job].strip() for job in JOBS if isinstance(models.get(job), str) and models[job].strip()}, ""


AUTO_MODES = ("off", "on", "all")


def load_auto(path: Path) -> str:
    """The saved auto mode; "off" when there is none or it is damaged."""
    try:
        mode = _read(path).get("auto", "off")
    except ValueError:
        return "off"
    return mode if mode in AUTO_MODES else "off"


def save_auto(path: Path, mode: str) -> str:
    """Save the auto mode and keep everything else in the file. Returns a warning, or ""."""
    try:
        data = _read(path)
    except ValueError:
        data = {}
    data["auto"] = mode
    return _write(path, data)


def load_ctx(path: Path) -> tuple[int | None, str]:
    """(saved context size or None, warning). The caller keeps it in range."""
    try:
        value = _read(path).get("num_ctx")
    except ValueError:
        return None, ""  # the models warning already says the file is damaged
    if value is None:
        return None, ""
    if isinstance(value, bool) or not isinstance(value, int):
        return None, f"Ignoring the saved num_ctx {value!r} in {path}: not a whole number."
    return value, ""


def save_ctx(path: Path, value: int) -> str:
    """Save the context size and keep everything else in the file. Returns a warning, or ""."""
    try:
        data = _read(path)
    except ValueError:
        data = {}
    data["num_ctx"] = value
    return _write(path, data)


def load_steps(path: Path) -> tuple[int | None, str]:
    """(saved step limit or None, warning). 0 means no limit; the caller keeps it in range."""
    try:
        value = _read(path).get("max_steps")
    except ValueError:
        return None, ""  # the models warning already says the file is damaged
    if value is None:
        return None, ""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None, f"Ignoring the saved max_steps {value!r} in {path}: not a whole number (0 is off)."
    return value, ""


def save_steps(path: Path, value: int) -> str:
    """Save the step limit (0: off) and keep everything else in the file. Returns a warning, or ""."""
    try:
        data = _read(path)
    except ValueError:
        data = {}
    data["max_steps"] = value
    return _write(path, data)


def save_models(path: Path, models: Mapping[str, str]) -> str:
    """Save these jobs and keep everything else in the file. Returns a warning, or ""."""
    try:
        data = _read(path)
    except ValueError:
        data = {}  # damaged: the user was told when picocoder started
    data["models"] = {**data.get("models", {}), **models}
    return _write(path, data)


def _write(path: Path, data: dict[str, Any]) -> str:
    draft = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        draft.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        draft.replace(path)
    except OSError as exc:
        return f"Could not save the choice, so it only counts until you close picocoder: {exc}"
    return ""
