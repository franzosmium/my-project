"""Airtable implementation of the StorageBackend interface with rate-limit safety."""

import os
import time
import uuid
from typing import Any

from pyairtable import Api
from urllib3.util.retry import Retry

from storage.base import StorageBackend

AIRTABLE_BATCH_LIMIT = 10
DEFAULT_BATCH_DELAY_SECONDS = 0.25  # <= 4 req/sec, safely below Airtable's 5 req/sec cap

_STATUS_TO_AIRTABLE = {
    "planned": "Draft",
    "pending_script_approval": "Draft",
    "pending_prompt_approval": "Draft",
    "draft": "Draft",
    "script_approved": "Approved",
    "prompts_approved": "Approved",
    "approved": "Approved",
    "generating_script": "Generating",
    "prompts_generated": "Generating",
    "generating": "Generating",
    "failed": "Failed",
    "error": "Failed",
    "frames_generated": "Done",
    "completed": "Done",
    "done": "Done",
}


def _to_airtable_status(raw_status: str | None) -> str:
    if not raw_status:
        return "Draft"
    return _STATUS_TO_AIRTABLE.get(raw_status.strip().lower(), "Draft")


def _clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Strip None values so Airtable never receives null for typed columns."""
    return {k: v for k, v in fields.items() if v is not None}


def _is_retryable_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc)
    return "429" in msg or "Too Many Requests" in msg


class AirtableBackend(StorageBackend):
    """Production/staging Airtable storage backend with batching and 429 backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        base_id: str | None = None,
        api: Api | None = None,
        batch_size: int = AIRTABLE_BATCH_LIMIT,
        batch_delay: float = DEFAULT_BATCH_DELAY_SECONDS,
        max_retries: int = 4,
        backoff_base: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("AIRTABLE_API_KEY", "")
        self.base_id = base_id or os.getenv("AIRTABLE_BASE_ID", "")
        self.batch_size = max(1, min(batch_size, AIRTABLE_BATCH_LIMIT))
        self.batch_delay = batch_delay
        self.max_retries = max_retries
        self.backoff_base = backoff_base

        if api is not None:
            self.api = api
        else:
            if not self.api_key:
                raise ValueError("AIRTABLE_API_KEY is required for AirtableBackend.")
            if not self.base_id:
                raise ValueError("AIRTABLE_BASE_ID is required for AirtableBackend.")
            retry_strategy = Retry(
                total=5,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
            )
            self.api = Api(self.api_key, retry_strategy=retry_strategy)

    def _table(self, table_name: str):
        return self.api.table(self.base_id, table_name)

    def _find_by_external_id(
        self, table_name: str, external_id: str
    ) -> dict[str, Any] | None:
        safe_id = external_id.replace("'", "\\'")
        records = self._table(table_name).all(formula=f"{{external_id}} = '{safe_id}'")
        return records[0] if records else None

    def _resolve_link(
        self,
        external_id: str | None,
        id_map: dict[str, str] | None,
        table_name: str,
    ) -> list[str] | None:
        if not external_id:
            return None
        if id_map and external_id in id_map:
            return [id_map[external_id]]
        existing = self._find_by_external_id(table_name, external_id)
        if existing:
            return [existing["id"]]
        raise ValueError(
            f"Cannot link {table_name} record '{external_id}': parent record not found."
        )

    def _batch_upsert(
        self,
        table_name: str,
        records: list[dict[str, Any]],
        key_fields: list[str] | None = None,
    ) -> dict[str, str]:
        """Chunk upserts into batches of 10 with pacing and 429 exponential backoff."""
        if not records:
            return {}

        table = self._table(table_name)
        keys = key_fields or ["external_id"]
        id_map: dict[str, str] = {}
        total_chunks = (len(records) + self.batch_size - 1) // self.batch_size

        for chunk_idx in range(total_chunks):
            start = chunk_idx * self.batch_size
            chunk = records[start : start + self.batch_size]
            payload = [{"fields": _clean_fields(rec)} for rec in chunk]

            response = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = table.batch_upsert(
                        payload, key_fields=keys, typecast=True
                    )
                    break
                except Exception as exc:
                    if not _is_retryable_error(exc) or attempt == self.max_retries:
                        raise
                    wait = self.backoff_base * (2**attempt)
                    time.sleep(wait)

            for rec in (response or {}).get("records", []):
                ext_id = rec.get("fields", {}).get("external_id")
                if ext_id and rec.get("id"):
                    id_map[str(ext_id)] = rec["id"]

            if chunk_idx < total_chunks - 1 and self.batch_delay > 0:
                time.sleep(self.batch_delay)

        return id_map

    def init(self) -> None:
        """Verify Airtable connectivity across the core tables."""
        for table_name in (
            "brands",
            "products",
            "projects",
            "ad_plans",
            "shots",
            "generation_log",
        ):
            self._table(table_name).all(max_records=1)

    # --- Brands ---
    def upsert_brands(self, records: list[dict[str, Any]]) -> dict[str, str]:
        payload = [
            {
                "external_id": r.get("brand_id") or f"brand_{uuid.uuid4().hex}",
                "name": r.get("name", ""),
                "mood": r.get("mood", ""),
                "style": r.get("style", ""),
                "colors": r.get("colors", ""),
                "cameras": r.get("cameras", ""),
                "lighting": r.get("lighting", ""),
                "surfaces": r.get("surfaces", ""),
                "forbidden": r.get("forbidden", ""),
                "notes": r.get("notes", ""),
                "created_at": r.get("created_at", ""),
            }
            for r in records
        ]
        return self._batch_upsert("brands", payload)

    def get_brand(self, brand_id: str) -> dict[str, Any] | None:
        rec = self._find_by_external_id("brands", brand_id)
        if not rec:
            return None
        fields = dict(rec.get("fields", {}))
        fields["brand_id"] = fields.get("external_id", brand_id)
        return fields

    def list_brands(self) -> list[dict[str, Any]]:
        records = self._table("brands").all()
        results = []
        for rec in records:
            fields = dict(rec.get("fields", {}))
            fields["brand_id"] = fields.get("external_id", rec["id"])
            results.append(fields)
        return results

    # --- Products ---
    def upsert_products(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        payload = []
        for r in records:
            payload.append(
                {
                    "external_id": r.get("product_id") or f"prod_{uuid.uuid4().hex}",
                    "brand": self._resolve_link(
                        r.get("brand_id"), brand_map, "brands"
                    ),
                    "name": r.get("name", ""),
                    "category": r.get("category", ""),
                    "key_feature": r.get("key_feature", ""),
                    "color": r.get("color", ""),
                    "photo_path": r.get("photo_path", ""),
                    "created_at": r.get("created_at", ""),
                }
            )
        return self._batch_upsert("products", payload)

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        rec = self._find_by_external_id("products", product_id)
        if not rec:
            return None
        fields = dict(rec.get("fields", {}))
        fields["product_id"] = fields.get("external_id", product_id)
        brand_links = fields.get("brand") or []
        fields["brand_id"] = None
        if brand_links:
            parent = self._table("brands").get(brand_links[0])
            fields["brand_id"] = parent.get("fields", {}).get("external_id")
        return fields

    def list_products(self, brand_id: str | None = None) -> list[dict[str, Any]]:
        records = self._table("products").all()
        brand_lookup = {
            r["id"]: r.get("fields", {}).get("external_id")
            for r in self._table("brands").all()
        }
        results = []
        for rec in records:
            fields = dict(rec.get("fields", {}))
            fields["product_id"] = fields.get("external_id", rec["id"])
            links = fields.get("brand") or []
            resolved_brand = brand_lookup.get(links[0]) if links else None
            fields["brand_id"] = resolved_brand
            if brand_id is None or resolved_brand == brand_id:
                results.append(fields)
        return results

    # --- Projects ---
    def upsert_projects(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        payload = [
            {
                "external_id": r.get("project_id") or f"proj_{uuid.uuid4().hex}",
                "brand": self._resolve_link(r.get("brand_id"), brand_map, "brands"),
                "client_name": r.get("client_name", ""),
                "name": r.get("name", ""),
                "status": r.get("status", "created"),
                "created_at": r.get("created_at", ""),
            }
            for r in records
        ]
        return self._batch_upsert("projects", payload)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        rec = self._find_by_external_id("projects", project_id)
        if not rec:
            return None
        fields = dict(rec.get("fields", {}))
        fields["project_id"] = fields.get("external_id", project_id)
        return fields

    # --- Ad Plans ---
    def upsert_ad_plans(
        self,
        records: list[dict[str, Any]],
        project_map: dict[str, str] | None = None,
        product_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        payload = []
        for r in records:
            raw_status = r.get("status", "planned")
            beats = r.get("music_beats", "[]")
            if isinstance(beats, list):
                import json

                beats = json.dumps(beats)
            payload.append(
                {
                    "external_id": r.get("plan_id") or f"plan_{uuid.uuid4().hex}",
                    "project": self._resolve_link(
                        r.get("project_id"), project_map, "projects"
                    ),
                    "product": self._resolve_link(
                        r.get("product_id"), product_map, "products"
                    ),
                    "status": _to_airtable_status(raw_status),
                    "pipeline_stage": raw_status,
                    "base_environment_prompt": r.get("base_environment_prompt", ""),
                    "global_image_seed": r.get("global_image_seed"),
                    "aspect_ratio": r.get("aspect_ratio", "9:16"),
                    "music_path": r.get("music_path", ""),
                    "music_bpm": r.get("music_bpm", 0.0),
                    "music_beats": beats,
                    "total_cost": r.get("total_cost", 0.0),
                    "output_path": r.get("output_path", ""),
                    "created_at": r.get("created_at", ""),
                }
            )
        return self._batch_upsert("ad_plans", payload)

    def get_ad_plan(self, plan_id: str) -> dict[str, Any] | None:
        rec = self._find_by_external_id("ad_plans", plan_id)
        if not rec:
            return None
        fields = dict(rec.get("fields", {}))
        fields["plan_id"] = fields.get("external_id", plan_id)
        if fields.get("pipeline_stage"):
            fields["status"] = fields["pipeline_stage"]
        product_links = fields.get("product") or []
        if product_links:
            parent = self._table("products").get(product_links[0])
            fields["product_id"] = parent.get("fields", {}).get("external_id")
        return fields

    def update_ad_plan(self, plan_id: str, updates: dict[str, Any]) -> None:
        rec = self._find_by_external_id("ad_plans", plan_id)
        if not rec:
            raise ValueError(f"Ad plan '{plan_id}' not found in Airtable.")
        patch = dict(updates)
        if "status" in patch:
            patch["pipeline_stage"] = patch["status"]
            patch["status"] = _to_airtable_status(patch["status"])
        self._table("ad_plans").update(rec["id"], _clean_fields(patch), typecast=True)

    # --- Shots ---
    def upsert_shots(
        self,
        records: list[dict[str, Any]],
        plan_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        payload = []
        for r in records:
            raw_status = r.get("status", "planned")
            shot_num = r.get("shot_number", 1)
            shot_id = r.get("shot_id") or f"{r['plan_id']}_{shot_num:02d}"
            payload.append(
                {
                    "external_id": shot_id,
                    "ad_plan": self._resolve_link(
                        r.get("plan_id"), plan_map, "ad_plans"
                    ),
                    "shot_number": shot_num,
                    "narrative_purpose": r.get("narrative_purpose", ""),
                    "visual_description": r.get("visual_description", ""),
                    "target_environment_prompt": r.get("target_environment_prompt", ""),
                    "motion_prompt": r.get("motion_prompt", ""),
                    "start_frame_path": r.get("start_frame_path", ""),
                    "end_frame_path": r.get("end_frame_path", ""),
                    "target_duration": r.get("target_duration"),
                    "raw_clip_path": r.get("raw_clip_path", ""),
                    "final_clip_path": r.get("final_clip_path", ""),
                    "status": _to_airtable_status(raw_status),
                    "pipeline_stage": raw_status,
                    "cost": r.get("cost", 0.0),
                    "created_at": r.get("created_at", ""),
                }
            )
        return self._batch_upsert("shots", payload)

    def list_shots_for_plan(self, plan_id: str) -> list[dict[str, Any]]:
        safe_prefix = plan_id.replace("'", "\\'")
        records = self._table("shots").all(
            formula=f"FIND('{safe_prefix}_', {{external_id}}) = 1"
        )
        results = []
        for rec in records:
            fields = dict(rec.get("fields", {}))
            fields["shot_id"] = fields.get("external_id", rec["id"])
            fields["plan_id"] = plan_id
            if fields.get("pipeline_stage"):
                fields["status"] = fields["pipeline_stage"]
            results.append(fields)
        results.sort(key=lambda s: s.get("shot_number", 0))
        return results

    def update_shot(self, shot_id: str, updates: dict[str, Any]) -> None:
        rec = self._find_by_external_id("shots", shot_id)
        if not rec:
            raise ValueError(f"Shot '{shot_id}' not found in Airtable.")
        patch = dict(updates)
        if "status" in patch:
            patch["pipeline_stage"] = patch["status"]
            patch["status"] = _to_airtable_status(patch["status"])
        self._table("shots").update(rec["id"], _clean_fields(patch), typecast=True)

    def replace_shots_for_plan(self, plan_id: str, shots: list[dict[str, Any]]) -> None:
        safe_prefix = plan_id.replace("'", "\\'")
        existing = self._table("shots").all(
            formula=f"FIND('{safe_prefix}_', {{external_id}}) = 1"
        )
        if existing:
            self._table("shots").batch_delete([r["id"] for r in existing])
        if shots:
            self.upsert_shots(shots)

    # --- Generation Log ---
    def upsert_generation_logs(
        self,
        records: list[dict[str, Any]],
        plan_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        payload = []
        for r in records:
            ext_id = r.get("external_id") or (
                f"log_{r['log_id']}"
                if r.get("log_id") is not None
                else f"{r['plan_id']}_{r['step']}_{uuid.uuid4().hex[:8]}"
            )
            payload.append(
                {
                    "external_id": ext_id,
                    "ad_plan": self._resolve_link(
                        r.get("plan_id"), plan_map, "ad_plans"
                    ),
                    "step": r.get("step", ""),
                    "status": r.get("status", ""),
                    "message": r.get("message", ""),
                    "cost": r.get("cost", 0.0),
                    "created_at": r.get("created_at", ""),
                }
            )
        return self._batch_upsert("generation_log", payload)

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
        self.upsert_generation_logs(
            [
                {
                    "external_id": external_id,
                    "plan_id": plan_id,
                    "step": step,
                    "status": status,
                    "message": message,
                    "cost": cost,
                }
            ],
            plan_map=plan_map,
        )
