"""What every skill shares: the model it uses and forced-format requests to it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from picocoder.display import StreamView, live_view
from picocoder.llm import model_in

if TYPE_CHECKING:
    from picocoder.main import App

STRING = {"type": "string"}


def text_list(low: int, high: int) -> dict[str, Any]:
    return {"type": "array", "minItems": low, "maxItems": high, "items": STRING}


def json_object(**properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties)}


def one_line(value: Any, limit: int = 200) -> str:
    text = " ".join(str(value or "").split()).replace("<!--", "").replace("-->", "")
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def clean_list(value: Any, limit: int = 200) -> list[str]:
    """Non-empty, distinct single lines from a model's list."""
    items = [one_line(item, limit) for item in value] if isinstance(value, list) else []
    return list(dict.fromkeys(item for item in items if re.search(r"\w", item)))


def find_how_to(root: Path) -> Path | None:
    """The user's "how to work with me" file in the workspace, however it is spelled."""
    try:
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"})
    except OSError:
        return None
    return next((p for p in files if "how to work" in re.sub(r"[-_\s]+", " ", p.stem.lower())), None)


class SkillRun:
    """One run of a skill. It never changes the user's chosen model."""

    temperature = 0.2

    def __init__(self, app: "App"):
        self.app = app
        self.console = app.console
        self.own_model = self.model = app.config.model_name
        self.ollama_ok = True

    def choose_model(self) -> None:
        wanted = self.app.config.models["plan"]
        if self.model != wanted and model_in(wanted, self.app.client.list_models()):
            self.app.client.unload(self.own_model)  # both together leave a 16 GB laptop almost no free memory
            self.model = wanted
        elif self.model != wanted:
            self.console.print(Text(f"{wanted}, your model for plans, is not pulled; using {self.model}.", style="yellow"))

    def ask_model(self, label: str, system: str, user: str, schema: dict[str, Any], max_tokens: int = 500):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        with live_view(StreamView(self.console, label)):
            return self.app.client.chat_json(self.model, messages, schema, max_tokens, self.temperature)

    def release_model(self) -> None:
        if self.model != self.own_model:
            self.app.client.unload(self.model)
