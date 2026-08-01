"""Backward-compatible adapter for the formal FastAPI server."""

from __future__ import annotations

import logging
from typing import Any

from yolov8.utils.system.config_schema import ApiConfig
from yolov8.utils.system.runtime_defaults import config_get, resolve_api_port

logger = logging.getLogger(__name__)


class APIServer:
    """Compatibility facade around :mod:`yolov8.api.server`.

    Older code imported ``yolov8.server.api.api_server``. This facade preserves
    that import path while delegating real work to the production API module.
    """

    def __init__(self, config: Any | None = None) -> None:
        self.config = config
        self._app = None

    @property
    def app(self):
        if self._app is None:
            from yolov8.api.server import create_app

            self._app = create_app(self.config)
        return self._app

    def create_app(self, config: Any | None = None):
        if config is not None:
            self.config = config
            self._app = None
        return self.app

    def start(self, host: str | None = None, port: int | None = None, reload: bool | None = None) -> None:
        if self.config is not None and host is None and port is None and reload is None:
            from yolov8.api.server import start_server

            start_server(self.config)
            return

        from yolov8.utils.common.env_config import get_config_manager
        from yolov8.api.server import run_api_server

        cfg = self.config or get_config_manager()
        run_api_server(
            host=host or str(config_get(cfg, "api.host", ApiConfig().host)),
            port=port if port is not None else resolve_api_port(cfg),
            reload=bool(
                reload
                if reload is not None
                else config_get(cfg, "api.reload", ApiConfig().reload)
            ),
        )

    def stop(self) -> None:
        logger.info("API server stop requested; uvicorn lifecycle is managed by its runner.")


api_server = APIServer()

__all__ = ["APIServer", "api_server"]
