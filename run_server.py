"""Convenience launcher for the FastAPI backend server."""

from __future__ import annotations

import uvicorn

from backend.config import settings


def main() -> None:
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=(settings.app_env == "development"),
    )


if __name__ == "__main__":
    main()
