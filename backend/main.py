"""FastAPI application entry point for CrystalEvolution AI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.config import settings
from backend.utils.logging_config import setup_logging

setup_logging(level=settings.log_level, log_file=settings.results_dir / "backend.log")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="LLM-guided + evolutionary + CHGNet crystal structure discovery platform.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins
        + ["http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    frontend_dist = settings.base_dir / "frontend" / "dist"
    assets_dir = frontend_dist / "assets"
    index_file = frontend_dist / "index.html"

    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def root():
        if index_file.exists():
            return FileResponse(str(index_file))
        return {
            "service": settings.app_name,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
