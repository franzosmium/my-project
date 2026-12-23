"""Lossless parent-first migration from SQLite to Airtable."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:
    from storage.airtable_backend import AirtableBackend


def read_sqlite_tables(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read all 6 tables from SQLite in dictionary form."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return {
            "brands": [
                dict(r)
                for r in conn.execute("SELECT * FROM brands ORDER BY brand_id").fetchall()
            ],
            "products": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM products ORDER BY product_id"
                ).fetchall()
            ],
            "projects": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM projects ORDER BY project_id"
                ).fetchall()
            ],
            "ad_plans": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM ad_plans ORDER BY plan_id"
                ).fetchall()
            ],
            "shots": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM shots ORDER BY plan_id, shot_number"
                ).fetchall()
            ],
            "generation_log": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM generation_log ORDER BY log_id"
                ).fetchall()
            ],
        }
    finally:
        conn.close()


def _dry_run_summary(data: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, str]]:
    """Simulate parent-first ID mapping and print a detailed preview without API calls."""
    print("[DRY-RUN] Previewing parent-first SQLite -> Airtable migration (no API writes):")

    brand_map = {r["brand_id"]: f"dry_rec_{r['brand_id']}" for r in data["brands"]}
    print(f"  [1/6] brands: {len(data['brands'])} record(s) -> {brand_map}")

    product_map = {r["product_id"]: f"dry_rec_{r['product_id']}" for r in data["products"]}
    for r in data["products"]:
        print(
            f"  [2/6] product {r['product_id']} -> brand link [{brand_map.get(r.get('brand_id'))}]"
        )
    if not data["products"]:
        print("  [2/6] products: 0 record(s)")

    project_map = {r["project_id"]: f"dry_rec_{r['project_id']}" for r in data["projects"]}
    for r in data["projects"]:
        print(
            f"  [3/6] project {r['project_id']} -> brand link [{brand_map.get(r.get('brand_id'))}]"
        )
    if not data["projects"]:
        print("  [3/6] projects: 0 record(s)")

    plan_map = {r["plan_id"]: f"dry_rec_{r['plan_id']}" for r in data["ad_plans"]}
    for r in data["ad_plans"]:
        print(
            f"  [4/6] ad_plan {r['plan_id']} -> project [{project_map.get(r.get('project_id'))}], "
            f"product [{product_map.get(r.get('product_id'))}]"
        )
    if not data["ad_plans"]:
        print("  [4/6] ad_plans: 0 record(s)")

    shot_map = {r["shot_id"]: f"dry_rec_{r['shot_id']}" for r in data["shots"]}
    for r in data["shots"]:
        print(
            f"  [5/6] shot {r['shot_id']} -> ad_plan [{plan_map.get(r.get('plan_id'))}]"
        )
    if not data["shots"]:
        print("  [5/6] shots: 0 record(s)")

    log_map = {
        f"log_{r['log_id']}": f"dry_rec_log_{r['log_id']}"
        for r in data["generation_log"]
    }
    for r in data["generation_log"]:
        print(
            f"  [6/6] log_{r['log_id']} ({r['step']}) -> ad_plan [{plan_map.get(r.get('plan_id'))}]"
        )
    if not data["generation_log"]:
        print("  [6/6] generation_log: 0 record(s)")

    print("[DRY-RUN] Complete. Zero Airtable requests executed.")
    return {
        "brands": brand_map,
        "products": product_map,
        "projects": project_map,
        "ad_plans": plan_map,
        "shots": shot_map,
        "generation_log": log_map,
    }


def migrate(
    db_path: Path,
    backend: AirtableBackend | None = None,
    dry_run: bool = False,
) -> dict[str, dict[str, str]]:
    """Migrate all 6 SQLite tables to Airtable in strict parent-first topological order."""
    data = read_sqlite_tables(db_path)

    if dry_run:
        return _dry_run_summary(data)

    if backend is None:
        from storage.airtable_backend import AirtableBackend

        backend = AirtableBackend()
    target = backend
    print(f"Starting live migration from '{db_path}' to Airtable...")

    brand_map = target.upsert_brands(data["brands"])
    print(f"  [1/6] Migrated {len(brand_map)} brand(s).")

    product_map = target.upsert_products(data["products"], brand_map=brand_map)
    print(f"  [2/6] Migrated {len(product_map)} product(s).")

    project_map = target.upsert_projects(data["projects"], brand_map=brand_map)
    print(f"  [3/6] Migrated {len(project_map)} project(s).")

    plan_map = target.upsert_ad_plans(
        data["ad_plans"], project_map=project_map, product_map=product_map
    )
    print(f"  [4/6] Migrated {len(plan_map)} ad plan(s).")

    shot_map = target.upsert_shots(data["shots"], plan_map=plan_map)
    print(f"  [5/6] Migrated {len(shot_map)} shot(s).")

    log_map = target.upsert_generation_logs(
        data["generation_log"], plan_map=plan_map
    )
    print(f"  [6/6] Migrated {len(log_map)} generation log(s).")

    print("[SUCCESS] SQLite -> Airtable migration complete.")
    return {
        "brands": brand_map,
        "products": product_map,
        "projects": project_map,
        "ad_plans": plan_map,
        "shots": shot_map,
        "generation_log": log_map,
    }


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Migrate SQLite data (6 tables) to Airtable in parent-first order."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "blueprint.db",
        help="Path to the source SQLite database (default: data/blueprint.db)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview record counts and linked ID mapping without writing to Airtable.",
    )
    args = parser.parse_args()
    migrate(db_path=args.db_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
