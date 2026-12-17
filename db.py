"""
BLUEPRINT ENGINE v3 - DATABASE LAYER
SQLite-based single-file database for local, zero-friction tracking.
"""

import sqlite3
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Any

DB_PATH = Path(__file__).parent / "data" / "blueprint.db"


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create or connect to the SQLite database with row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH):
    """Initialize and migrate all database tables."""
    conn = get_db_connection(db_path)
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

        # Safe migration check for existing databases
        _migrate_columns(conn)

    conn.close()


def _migrate_columns(conn: sqlite3.Connection):
    """Ensure existing tables are migrated if created under the previous schema."""
    # Check ad_plans columns
    plan_cols = [row["name"] for row in conn.execute("PRAGMA table_info(ad_plans)").fetchall()]
    if "base_environment_prompt" not in plan_cols:
        conn.execute("ALTER TABLE ad_plans ADD COLUMN base_environment_prompt TEXT;")
    if "global_image_seed" not in plan_cols:
        conn.execute("ALTER TABLE ad_plans ADD COLUMN global_image_seed INTEGER;")
    if "aspect_ratio" not in plan_cols:
        conn.execute("ALTER TABLE ad_plans ADD COLUMN aspect_ratio TEXT DEFAULT '9:16';")

    # Check shots columns
    shot_cols = [row["name"] for row in conn.execute("PRAGMA table_info(shots)").fetchall()]
    if "narrative_purpose" not in shot_cols:
        if "role" in shot_cols:
            try:
                conn.execute("ALTER TABLE shots RENAME COLUMN role TO narrative_purpose;")
            except sqlite3.OperationalError:
                conn.execute("ALTER TABLE shots ADD COLUMN narrative_purpose TEXT;")
        else:
            conn.execute("ALTER TABLE shots ADD COLUMN narrative_purpose TEXT;")

    if "visual_description" not in shot_cols:
        if "description" in shot_cols:
            try:
                conn.execute("ALTER TABLE shots RENAME COLUMN description TO visual_description;")
            except sqlite3.OperationalError:
                conn.execute("ALTER TABLE shots ADD COLUMN visual_description TEXT;")
        else:
            conn.execute("ALTER TABLE shots ADD COLUMN visual_description TEXT;")

    if "target_environment_prompt" not in shot_cols:
        conn.execute("ALTER TABLE shots ADD COLUMN target_environment_prompt TEXT;")


def _get_next_id(table_name: str, id_column: str, prefix: str, db_path: Path = DB_PATH) -> str:
    """Generate sequential IDs like brand_001, prod_001, plan_001."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute(f"SELECT {id_column} FROM {table_name} ORDER BY rowid DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()

    if not row or not row[0]:
        return f"{prefix}_001"

    last_id = row[0]
    try:
        last_num = int(last_id.split("_")[-1])
        return f"{prefix}_{last_num + 1:03d}"
    except (ValueError, IndexError):
        return f"{prefix}_001"


# --- BRAND CRUD ---

def create_brand(data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    conn = get_db_connection(db_path)
    brand_id = data.get("brand_id") or _get_next_id("brands", "brand_id", "brand", db_path)
    with conn:
        conn.execute("""
            INSERT INTO brands (brand_id, name, mood, style, colors, cameras, lighting, surfaces, forbidden, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            brand_id,
            data.get("name", "Unnamed Brand"),
            data.get("mood", ""),
            data.get("style", ""),
            data.get("colors", ""),
            data.get("cameras", ""),
            data.get("lighting", ""),
            data.get("surfaces", ""),
            data.get("forbidden", ""),
            data.get("notes", "")
        ))
    conn.close()
    return brand_id


def get_brand(brand_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    row = conn.execute("SELECT * FROM brands WHERE brand_id = ?", (brand_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_brands(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM brands ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# --- PRODUCT CRUD ---

def create_product(data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    conn = get_db_connection(db_path)
    product_id = data.get("product_id") or _get_next_id("products", "product_id", "prod", db_path)
    with conn:
        conn.execute("""
            INSERT INTO products (product_id, brand_id, name, category, key_feature, color, photo_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            product_id,
            data.get("brand_id"),
            data.get("name", "Unnamed Product"),
            data.get("category", ""),
            data.get("key_feature", ""),
            data.get("color", ""),
            data.get("photo_path", "")
        ))
    conn.close()
    return product_id


def get_product(product_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    row = conn.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_products(brand_id: Optional[str] = None, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    if brand_id:
        rows = conn.execute("SELECT * FROM products WHERE brand_id = ? ORDER BY created_at DESC", (brand_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM products ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# --- PROJECT CRUD ---

def create_project(data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    conn = get_db_connection(db_path)
    project_id = data.get("project_id") or _get_next_id("projects", "project_id", "proj", db_path)
    with conn:
        conn.execute("""
            INSERT INTO projects (project_id, brand_id, client_name, name, status)
            VALUES (?, ?, ?, ?, ?)
        """, (
            project_id,
            data.get("brand_id"),
            data.get("client_name", ""),
            data.get("name", "New Project"),
            data.get("status", "created")
        ))
    conn.close()
    return project_id


def get_project(project_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# --- AD PLANS CRUD ---

def create_ad_plan(data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    conn = get_db_connection(db_path)
    plan_id = data.get("plan_id") or _get_next_id("ad_plans", "plan_id", "plan", db_path)
    seed = data.get("global_image_seed")
    if seed is None:
        seed = random.randint(1, 2147483647)

    with conn:
        conn.execute("""
            INSERT INTO ad_plans (
                plan_id, project_id, product_id, base_environment_prompt,
                global_image_seed, aspect_ratio, music_path, music_bpm, music_beats,
                status, total_cost, output_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            plan_id,
            data.get("project_id"),
            data.get("product_id"),
            data.get("base_environment_prompt", ""),
            seed,
            data.get("aspect_ratio", "9:16"),
            data.get("music_path", ""),
            data.get("music_bpm", 0.0),
            json.dumps(data.get("music_beats", [])),
            data.get("status", "planned"),
            data.get("total_cost", 0.0),
            data.get("output_path", "")
        ))
    conn.close()
    return plan_id


def get_ad_plan(plan_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    row = conn.execute("SELECT * FROM ad_plans WHERE plan_id = ?", (plan_id,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    if d.get("music_beats"):
        try:
            d["music_beats"] = json.loads(d["music_beats"])
        except Exception:
            d["music_beats"] = []
    return d


def update_ad_plan(plan_id: str, updates: Dict[str, Any], db_path: Path = DB_PATH):
    conn = get_db_connection(db_path)
    fields = []
    values = []
    for k, v in updates.items():
        if k == "music_beats" and isinstance(v, list):
            v = json.dumps(v)
        fields.append(f"{k} = ?")
        values.append(v)
    values.append(plan_id)
    with conn:
        conn.execute(f"UPDATE ad_plans SET {', '.join(fields)} WHERE plan_id = ?", tuple(values))
    conn.close()


# --- SHOTS CRUD ---

def create_shot(data: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    conn = get_db_connection(db_path)
    plan_id = data["plan_id"]
    shot_num = data.get("shot_number", 1)
    shot_id = data.get("shot_id") or f"{plan_id}_{shot_num:02d}"

    # Backwards compatibility fallbacks if old keys were provided
    narrative_purpose = data.get("narrative_purpose") or data.get("role", "hero")
    visual_description = data.get("visual_description") or data.get("description", "")
    target_environment_prompt = (
        data.get("target_environment_prompt")
        or data.get("end_frame_prompt")
        or data.get("start_frame_prompt", "")
    )

    with conn:
        conn.execute("""
            INSERT OR REPLACE INTO shots (
                shot_id, plan_id, shot_number, narrative_purpose, visual_description,
                target_environment_prompt, start_frame_path, end_frame_path,
                motion_prompt, target_duration, raw_clip_path, final_clip_path,
                status, cost
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            shot_id,
            plan_id,
            shot_num,
            narrative_purpose,
            visual_description,
            target_environment_prompt,
            data.get("start_frame_path", ""),
            data.get("end_frame_path", ""),
            data.get("motion_prompt", ""),
            data.get("target_duration", 4.0),
            data.get("raw_clip_path", ""),
            data.get("final_clip_path", ""),
            data.get("status", "planned"),
            data.get("cost", 0.0)
        ))
    conn.close()
    return shot_id


def list_shots_for_plan(plan_id: str, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM shots WHERE plan_id = ? ORDER BY shot_number ASC", (plan_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_shot(shot_id: str, updates: Dict[str, Any], db_path: Path = DB_PATH):
    conn = get_db_connection(db_path)
    fields = []
    values = []
    for k, v in updates.items():
        fields.append(f"{k} = ?")
        values.append(v)
    values.append(shot_id)
    with conn:
        conn.execute(f"UPDATE shots SET {', '.join(fields)} WHERE shot_id = ?", tuple(values))
    conn.close()
