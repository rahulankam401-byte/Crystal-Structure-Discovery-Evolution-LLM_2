"""Convenience launcher for the FastAPI backend server."""

from __future__ import annotations

import uvicorn

from backend.config import settings


def main() -> None:
    use_reload = settings.app_env == "development"
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=use_reload,
        reload_dirs=[str(settings.base_dir / "backend")] if use_reload else None,
    )


if __name__ == "__main__":
    main()
