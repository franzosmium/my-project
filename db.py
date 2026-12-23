"""
BLUEPRINT ENGINE v3 - DATABASE LAYER
Backwards-compatible facade delegating tasks to storage.SQLiteBackend"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from storage import DEFAULT_DB_PATH, SQLiteBackend

DB_PATH = DEFAULT_DB_PATH


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize and migrate all database tables."""
    SQLiteBackend(db_path).init()


def create_brand(data: dict[str, Any], db_path: Path = DB_PATH) -> str:
    id_map = SQLiteBackend(db_path).upsert_brands([data])
    return next(iter(id_map.keys()))


def get_brand(brand_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    return SQLiteBackend(db_path).get_brand(brand_id)


def list_brands(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    return SQLiteBackend(db_path).list_brands()


def create_product(data: dict[str, Any], db_path: Path = DB_PATH) -> str:
    id_map = SQLiteBackend(db_path).upsert_products([data])
    return next(iter(id_map.keys()))


def get_product(product_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    return SQLiteBackend(db_path).get_product(product_id)


def list_products(
    brand_id: str | None = None, db_path: Path = DB_PATH
) -> list[dict[str, Any]]:
    return SQLiteBackend(db_path).list_products(brand_id=brand_id)


def create_project(data: dict[str, Any], db_path: Path = DB_PATH) -> str:
    id_map = SQLiteBackend(db_path).upsert_projects([data])
    return next(iter(id_map.keys()))


def get_project(project_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    return SQLiteBackend(db_path).get_project(project_id)


def create_ad_plan(data: dict[str, Any], db_path: Path = DB_PATH) -> str:
    id_map = SQLiteBackend(db_path).upsert_ad_plans([data])
    return next(iter(id_map.keys()))


def get_ad_plan(plan_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    return SQLiteBackend(db_path).get_ad_plan(plan_id)


def update_ad_plan(
    plan_id: str, updates: dict[str, Any], db_path: Path = DB_PATH
) -> None:
    SQLiteBackend(db_path).update_ad_plan(plan_id, updates)


def create_shot(data: dict[str, Any], db_path: Path = DB_PATH) -> str:
    id_map = SQLiteBackend(db_path).upsert_shots([data])
    return next(iter(id_map.keys()))


def list_shots_for_plan(
    plan_id: str, db_path: Path = DB_PATH
) -> list[dict[str, Any]]:
    return SQLiteBackend(db_path).list_shots_for_plan(plan_id)


def update_shot(
    shot_id: str, updates: dict[str, Any], db_path: Path = DB_PATH
) -> None:
    SQLiteBackend(db_path).update_shot(shot_id, updates)
