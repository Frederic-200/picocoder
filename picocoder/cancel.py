"""Let Ctrl+C stop a network request at once."""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable


def run_cancellable(work: Callable[[], Any], on_cancel: Callable[[], None]) -> Any:
    """Run `work` in a helper thread and return its result, or raise its error.

    On Windows, Python cannot react to Ctrl+C while the main thread waits for network data, and a model
    can take minutes to send its first word. Here the main thread only waits for the helper. `on_cancel`
    must close the connection, which also ends the helper and makes Ollama stop.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = work()
        except BaseException as exc:  # raised again in the main thread
            box["error"] = exc

    helper = threading.Thread(target=target, daemon=True)
    try:
        helper.start()
        while helper.is_alive():
            helper.join(0.05)
    except KeyboardInterrupt:
        on_cancel()
        raise
    if "error" in box:
        raise box["error"]
    return box["result"]


def cancellable(method: Callable[..., Any]) -> Callable[..., Any]:
    """For methods of a class whose reset() closes its connection and prepares a new one."""

    @functools.wraps(method)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        return run_cancellable(lambda: method(self, *args, **kwargs), self.reset)

    return run
