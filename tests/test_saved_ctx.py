"""/ctx is saved for all projects, like the models and the auto mode; env and --ctx still win for one run."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from picocoder.config import Config, load_config, parse_cli
from picocoder.main import App


def app_with(tmp_path: Path, settings: Path | None):
    out = io.StringIO()
    cfg = Config(workspace_root=tmp_path.resolve(), settings_file=settings)
    return App(cfg, client=None, console=Console(file=out, width=200), ask=lambda q: "n"), out, cfg  # type: ignore[arg-type]


def test_ctx_is_saved_and_keeps_the_rest(tmp_path: Path):
    settings = tmp_path / "home" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"models": {"code": "qwen2.5-coder:3b"}, "auto": "on"}), encoding="utf-8")
    app, out, cfg = app_with(tmp_path, settings)
    app.handle_command("/ctx 10000")
    assert cfg.num_ctx == 10000 and "num_ctx = 10,000 (saved for all projects)" in out.getvalue()
    assert "3.4 GB at 10,000" in out.getvalue()
    assert json.loads(settings.read_text(encoding="utf-8")) == {"models": {"code": "qwen2.5-coder:3b"}, "auto": "on", "num_ctx": 10000}
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)
    assert config.num_ctx == 10000 and warnings == []  # a saved value is not warned about on every start
    assert config.models["code"] == "qwen2.5-coder:3b" and config.auto_safe_shell


def test_env_and_flag_win_over_the_saved_value(tmp_path: Path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"num_ctx": 10000}), encoding="utf-8")
    config, warnings = load_config(None, env={"PICOCODER_NUM_CTX": "6144"}, workspace_root=tmp_path, settings_file=settings)
    assert config.num_ctx == 6144 and warnings == []
    config, warnings = load_config(parse_cli(["--ctx", "12000"]), env={"PICOCODER_NUM_CTX": "6144"}, workspace_root=tmp_path, settings_file=settings)
    assert config.num_ctx == 12000 and any("12,000 is above 6,144" in w for w in warnings)


@pytest.mark.parametrize("saved, ctx, warned", [
    ("oops", 4096, "not a whole number"), (True, 4096, "not a whole number"), (1.5, 4096, "not a whole number"),
    (999999, 32768, "out of range"), (100, 2048, "out of range"), (None, 4096, ""),
])
def test_bad_saved_values(tmp_path: Path, saved, ctx, warned):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"num_ctx": saved} if saved is not None else {}), encoding="utf-8")
    config, warnings = load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)
    assert config.num_ctx == ctx
    assert any(warned in w for w in warnings) if warned else warnings == []


def test_damaged_file_and_no_file(tmp_path: Path):
    settings = tmp_path / "settings.json"
    settings.write_text("{ not json", encoding="utf-8")
    config, _ = load_config(None, env={}, workspace_root=tmp_path, settings_file=settings)
    assert config.num_ctx == 4096
    app, out, cfg = app_with(tmp_path, settings)
    app.handle_command("/ctx 8192")
    assert json.loads(settings.read_text(encoding="utf-8")) == {"num_ctx": 8192}  # like /model: a damaged file is replaced
    app, out, cfg = app_with(tmp_path, None)
    app.handle_command("/ctx 6144")
    assert cfg.num_ctx == 6144 and "(this session only)" in out.getvalue() and "3.4 GB" not in out.getvalue()


def test_file_that_cannot_be_written(tmp_path: Path):
    settings = tmp_path / "settings.json"
    settings.mkdir()  # a folder in its place: writing fails
    app, out, cfg = app_with(tmp_path, settings)
    app.handle_command("/ctx 8192")
    text = out.getvalue()
    assert cfg.num_ctx == 8192 and "only counts until you close picocoder" in text and "saved for all projects" not in text
