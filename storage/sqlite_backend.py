"""SQLite implementation of the StorageBackend interface."""

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from storage.base import StorageBackend

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "blueprint.db"


class SQLiteBackend(StorageBackend):
    """Local SQLite storage backend for offline development and fast testing."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init(self) -> None:
        """Initialize and migrate all 6 SQLite tables."""
        conn = self._connect()
        with conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS brands (
                brand_id    TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                mood        TEXT,
                style       TEXT,
                colors      TEXT,
                cameras     TEXT,
                lighting    TEXT,
                surfaces    TEXT,
                forbidden   TEXT,
                notes       TEXT,
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS products (
                product_id  TEXT PRIMARY KEY,
                brand_id    TEXT REFERENCES brands(brand_id) ON DELETE CASCADE,
                name        TEXT NOT NULL,
                category    TEXT,
                key_feature TEXT,
                color       TEXT,
                photo_path  TEXT,
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS projects (
                project_id  TEXT PRIMARY KEY,
                brand_id    TEXT REFERENCES brands(brand_id) ON DELETE SET NULL,
                client_name TEXT,
                name        TEXT,
                status      TEXT DEFAULT 'created',
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS ad_plans (
                plan_id                 TEXT PRIMARY KEY,
                project_id              TEXT REFERENCES projects(project_id) ON DELETE CASCADE,
                product_id              TEXT REFERENCES products(product_id) ON DELETE CASCADE,
                base_environment_prompt TEXT,
                global_image_seed       INTEGER,
                aspect_ratio            TEXT DEFAULT '9:16',
                music_path              TEXT,
                music_bpm               REAL,
                music_beats             TEXT,
                status                  TEXT DEFAULT 'planned',
                total_cost              REAL DEFAULT 0,
                output_path             TEXT,
                created_at              TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS shots (
                shot_id                     TEXT PRIMARY KEY,
                plan_id                     TEXT REFERENCES ad_plans(plan_id) ON DELETE CASCADE,
                shot_number                 INTEGER,
                narrative_purpose           TEXT,
                visual_description          TEXT,
                target_environment_prompt   TEXT,
                start_frame_path            TEXT,
                end_frame_path              TEXT,
                motion_prompt               TEXT,
                target_duration             REAL,
                raw_clip_path               TEXT,
                final_clip_path             TEXT,
                status                      TEXT DEFAULT 'planned',
                cost                        REAL DEFAULT 0,
                created_at                  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS generation_log (
                log_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id     TEXT,
                step        TEXT,
                status      TEXT,
                message     TEXT,
                cost        REAL DEFAULT 0,
                created_at  TEXT DEFAULT (datetime('now'))
            );
            """)
            self._migrate_columns(conn)
        conn.close()

    @staticmethod
    def _migrate_columns(conn: sqlite3.Connection) -> None:
        plan_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(ad_plans)").fetchall()
        ]
        if "base_environment_prompt" not in plan_cols:
            conn.execute("ALTER TABLE ad_plans ADD COLUMN base_environment_prompt TEXT;")
        if "global_image_seed" not in plan_cols:
            conn.execute("ALTER TABLE ad_plans ADD COLUMN global_image_seed INTEGER;")
        if "aspect_ratio" not in plan_cols:
            conn.execute(
                "ALTER TABLE ad_plans ADD COLUMN aspect_ratio TEXT DEFAULT '9:16';"
            )

        shot_cols = [
            row["name"] for row in conn.execute("PRAGMA table_info(shots)").fetchall()
        ]
        if "narrative_purpose" not in shot_cols:
            conn.execute("ALTER TABLE shots ADD COLUMN narrative_purpose TEXT;")
        if "visual_description" not in shot_cols:
            conn.execute("ALTER TABLE shots ADD COLUMN visual_description TEXT;")
        if "target_environment_prompt" not in shot_cols:
            conn.execute("ALTER TABLE shots ADD COLUMN target_environment_prompt TEXT;")

    @staticmethod
    def _next_id(conn: sqlite3.Connection, table: str, id_col: str, prefix: str) -> str:
        suffix_start = len(prefix) + 2
        (last_num,) = conn.execute(
            f"""
            SELECT MAX(CAST(SUBSTR({id_col}, ?) AS INTEGER))
            FROM {table}
            WHERE {id_col} GLOB ? AND SUBSTR({id_col}, ?) NOT GLOB '*[^0-9]*'
            """,
            (suffix_start, f"{prefix}_[0-9]*", suffix_start),
        ).fetchone()
        return f"{prefix}_{(last_num or 0) + 1:03d}"

    # --- Brands ---
    def upsert_brands(self, records: list[dict[str, Any]]) -> dict[str, str]:
        id_map: dict[str, str] = {}
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for data in records:
                brand_id = data.get("brand_id") or self._next_id(
                    conn, "brands", "brand_id", "brand"
                )
                conn.execute(
                    """
                    INSERT INTO brands (
                        brand_id, name, mood, style, colors, cameras,
                        lighting, surfaces, forbidden, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(brand_id) DO UPDATE SET
                        name = excluded.name,
                        mood = excluded.mood,
                        style = excluded.style,
                        colors = excluded.colors,
                        cameras = excluded.cameras,
                        lighting = excluded.lighting,
                        surfaces = excluded.surfaces,
                        forbidden = excluded.forbidden,
                        notes = excluded.notes
                    """,
                    (
                        brand_id,
                        data.get("name", "Unnamed Brand"),
                        data.get("mood", ""),
                        data.get("style", ""),
                        data.get("colors", ""),
                        data.get("cameras", ""),
                        data.get("lighting", ""),
                        data.get("surfaces", ""),
                        data.get("forbidden", ""),
                        data.get("notes", ""),
                    ),
                )
                id_map[brand_id] = brand_id
        return id_map

    def get_brand(self, brand_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM brands WHERE brand_id = ?", (brand_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def list_brands(self) -> list[dict[str, Any]]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM brands ORDER BY created_at DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Products ---
    def upsert_products(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        id_map: dict[str, str] = {}
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for data in records:
                product_id = data.get("product_id") or self._next_id(
                    conn, "products", "product_id", "prod"
                )
                conn.execute(
                    """
                    INSERT INTO products (
                        product_id, brand_id, name, category, key_feature, color, photo_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(product_id) DO UPDATE SET
                        brand_id = excluded.brand_id,
                        name = excluded.name,
                        category = excluded.category,
                        key_feature = excluded.key_feature,
                        color = excluded.color,
                        photo_path = excluded.photo_path
                    """,
                    (
                        product_id,
                        data.get("brand_id"),
                        data.get("name", "Unnamed Product"),
                        data.get("category", ""),
                        data.get("key_feature", ""),
                        data.get("color", ""),
                        data.get("photo_path", ""),
                    ),
                )
                id_map[product_id] = product_id
        return id_map

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM products WHERE product_id = ?", (product_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def list_products(self, brand_id: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        if brand_id:
            rows = conn.execute(
                "SELECT * FROM products WHERE brand_id = ? ORDER BY created_at DESC",
                (brand_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM products ORDER BY created_at DESC"
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Projects ---
    def upsert_projects(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        id_map: dict[str, str] = {}
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for data in records:
                project_id = data.get("project_id") or self._next_id(
                    conn, "projects", "project_id", "proj"
                )
                conn.execute(
                    """
                    INSERT INTO projects (
                        project_id, brand_id, client_name, name, status
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(project_id) DO UPDATE SET
                        brand_id = excluded.brand_id,
                        client_name = excluded.client_name,
                        name = excluded.name,
                        status = excluded.status
                    """,
                    (
                        project_id,
                        data.get("brand_id"),
                        data.get("client_name", ""),
                        data.get("name", "New Project"),
                        data.get("status", "created"),
                    ),
                )
                id_map[project_id] = project_id
        return id_map

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM projects WHERE project_id = ?", (project_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    # --- Ad Plans ---
    def upsert_ad_plans(
        self,
        records: list[dict[str, Any]],
        project_map: dict[str, str] | None = None,
        product_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        id_map: dict[str, str] = {}
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for data in records:
                plan_id = data.get("plan_id") or self._next_id(
                    conn, "ad_plans", "plan_id", "plan"
                )
                seed = data.get("global_image_seed")
                if seed is None:
                    seed = random.randint(1, 2147483647)
                beats = data.get("music_beats", [])
                beats_json = json.dumps(beats) if isinstance(beats, list) else str(beats)
                conn.execute(
                    """
                    INSERT INTO ad_plans (
                        plan_id, project_id, product_id, base_environment_prompt,
                        global_image_seed, aspect_ratio, music_path, music_bpm,
                        music_beats, status, total_cost, output_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(plan_id) DO UPDATE SET
                        project_id = excluded.project_id,
                        product_id = excluded.product_id,
                        base_environment_prompt = excluded.base_environment_prompt,
                        global_image_seed = excluded.global_image_seed,
                        aspect_ratio = excluded.aspect_ratio,
                        music_path = excluded.music_path,
                        music_bpm = excluded.music_bpm,
                        music_beats = excluded.music_beats,
                        status = excluded.status,
                        total_cost = excluded.total_cost,
                        output_path = excluded.output_path
                    """,
                    (
                        plan_id,
                        data.get("project_id"),
                        data.get("product_id"),
                        data.get("base_environment_prompt", ""),
                        seed,
                        data.get("aspect_ratio", "9:16"),
                        data.get("music_path", ""),
                        data.get("music_bpm", 0.0),
                        beats_json,
                        data.get("status", "planned"),
                        data.get("total_cost", 0.0),
                        data.get("output_path", ""),
                    ),
                )
                id_map[plan_id] = plan_id
        return id_map

    def get_ad_plan(self, plan_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM ad_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        conn.close()
        if not row:
            return None
        plan = dict(row)
        if plan.get("music_beats"):
            try:
                plan["music_beats"] = json.loads(plan["music_beats"])
            except (TypeError, ValueError):
                plan["music_beats"] = []
        return plan

    def update_ad_plan(self, plan_id: str, updates: dict[str, Any]) -> None:
        if not updates:
            return
        fields = []
        values = []
        for k, v in updates.items():
            if k == "music_beats" and isinstance(v, list):
                v = json.dumps(v)
            fields.append(f"{k} = ?")
            values.append(v)
        values.append(plan_id)
        conn = self._connect()
        with conn:
            conn.execute(
                f"UPDATE ad_plans SET {', '.join(fields)} WHERE plan_id = ?",
                tuple(values),
            )
        conn.close()

    # --- Shots ---
    def upsert_shots(
        self,
        records: list[dict[str, Any]],
        plan_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        with closing(self._connect()) as conn, conn:
            return self._upsert_shots(conn, records)

    @staticmethod
    def _upsert_shots(
        conn: sqlite3.Connection, records: list[dict[str, Any]]
    ) -> dict[str, str]:
        id_map: dict[str, str] = {}
        for data in records:
            plan_id = data["plan_id"]
            shot_num = data.get("shot_number", 1)
            shot_id = data.get("shot_id") or f"{plan_id}_{shot_num:02d}"
            conn.execute(
                """
                INSERT INTO shots (
                    shot_id, plan_id, shot_number, narrative_purpose,
                    visual_description, target_environment_prompt,
                    start_frame_path, end_frame_path, motion_prompt,
                    target_duration, raw_clip_path, final_clip_path,
                    status, cost
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(shot_id) DO UPDATE SET
                    plan_id = excluded.plan_id,
                    shot_number = excluded.shot_number,
                    narrative_purpose = excluded.narrative_purpose,
                    visual_description = excluded.visual_description,
                    target_environment_prompt = excluded.target_environment_prompt,
                    start_frame_path = excluded.start_frame_path,
                    end_frame_path = excluded.end_frame_path,
                    motion_prompt = excluded.motion_prompt,
                    target_duration = excluded.target_duration,
                    raw_clip_path = excluded.raw_clip_path,
                    final_clip_path = excluded.final_clip_path,
                    status = excluded.status,
                    cost = excluded.cost
                """,
                (
                    shot_id,
                    plan_id,
                    shot_num,
                    data.get("narrative_purpose", ""),
                    data.get("visual_description", ""),
                    data.get("target_environment_prompt", ""),
                    data.get("start_frame_path", ""),
                    data.get("end_frame_path", ""),
                    data.get("motion_prompt", ""),
                    data.get("target_duration", 4.0),
                    data.get("raw_clip_path", ""),
                    data.get("final_clip_path", ""),
                    data.get("status", "planned"),
                    data.get("cost", 0.0),
                ),
            )
            id_map[shot_id] = shot_id
        return id_map

    def list_shots_for_plan(self, plan_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM shots WHERE plan_id = ? ORDER BY shot_number ASC",
            (plan_id,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def update_shot(self, shot_id: str, updates: dict[str, Any]) -> None:
        if not updates:
            return
        fields = [f"{k} = ?" for k in updates]
        values = list(updates.values()) + [shot_id]
        conn = self._connect()
        with conn:
            conn.execute(
                f"UPDATE shots SET {', '.join(fields)} WHERE shot_id = ?",
                tuple(values),
            )
        conn.close()

    def replace_shots_for_plan(self, plan_id: str, shots: list[dict[str, Any]]) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM shots WHERE plan_id = ?", (plan_id,))
            self._upsert_shots(conn, shots)

    # --- Generation Log ---
    def log_generation(
        self,
        plan_id: str,
        step: str,
        status: str,
        message: str,
        cost: float = 0.0,
        external_id: str | None = None,
        plan_map: dict[str, str] | None = None,
    ) -> None:
        conn = self._connect()
        with conn:
            conn.execute(
                """
                INSERT INTO generation_log (plan_id, step, status, message, cost)
                VALUES (?, ?, ?, ?, ?)
                """,
                (plan_id, step, status, message, cost),
            )
        conn.close()
