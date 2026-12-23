"""Storage backend factory for My Project."""

import os
from pathlib import Path

from dotenv import load_dotenv

from storage.base import StorageBackend
from storage.sqlite_backend import DEFAULT_DB_PATH, SQLiteBackend

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_storage_backend(
    backend_name: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> StorageBackend:
    """Return the configured StorageBackend ('sqlite' by default, 'airtable' for staging/prod)."""
    selected = (backend_name or os.getenv("STORAGE_BACKEND", "sqlite")).strip().lower()
    if selected == "sqlite":
        return SQLiteBackend(db_path=db_path)
    if selected == "airtable":
        from storage.airtable_backend import AirtableBackend

        return AirtableBackend()
    raise ValueError(
        f"Unknown STORAGE_BACKEND '{selected}'. Expected 'sqlite' or 'airtable'."
    )


def resolve_storage(
    storage: StorageBackend | None = None,
    db_path: object | None = None,
) -> StorageBackend:
    """Return an explicit backend, a path-bound SQLiteBackend, or the env default."""
    if storage is not None:
        return storage
    if db_path is not None:
        return SQLiteBackend(db_path=Path(str(db_path)))
    return get_storage_backend()


__all__ = [
    "DEFAULT_DB_PATH",
    "SQLiteBackend",
    "StorageBackend",
    "get_storage_backend",
    "resolve_storage",
]
