"""Abstract storage interface for My Project persistence backends."""

from abc import ABC, abstractmethod
from typing import Any


class StorageBackend(ABC):
    """Repository/Adapter interface decoupling domain logic from persistence."""

    @abstractmethod
    def init(self) -> None:
        """Initialize storage schema or verify connection."""

    # --- Brands ---
    @abstractmethod
    def upsert_brands(self, records: list[dict[str, Any]]) -> dict[str, str]:
        """Upsert brand records and return {external_id: backend_id}."""

    @abstractmethod
    def get_brand(self, brand_id: str) -> dict[str, Any] | None:
        """Fetch a single brand by ID."""

    @abstractmethod
    def list_brands(self) -> list[dict[str, Any]]:
        """List all brands."""

    # --- Products ---
    @abstractmethod
    def upsert_products(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Upsert product records and return {external_id: backend_id}."""

    @abstractmethod
    def get_product(self, product_id: str) -> dict[str, Any] | None:
        """Fetch a single product by ID."""

    @abstractmethod
    def list_products(self, brand_id: str | None = None) -> list[dict[str, Any]]:
        """List products, optionally filtered by brand_id."""

    # --- Projects ---
    @abstractmethod
    def upsert_projects(
        self,
        records: list[dict[str, Any]],
        brand_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Upsert project records and return {external_id: backend_id}."""

    @abstractmethod
    def get_project(self, project_id: str) -> dict[str, Any] | None:
        """Fetch a single project by ID."""

    # --- Ad Plans ---
    @abstractmethod
    def upsert_ad_plans(
        self,
        records: list[dict[str, Any]],
        project_map: dict[str, str] | None = None,
        product_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Upsert ad plan records and return {external_id: backend_id}."""

    @abstractmethod
    def get_ad_plan(self, plan_id: str) -> dict[str, Any] | None:
        """Fetch a single ad plan by ID."""

    @abstractmethod
    def update_ad_plan(self, plan_id: str, updates: dict[str, Any]) -> None:
        """Update fields on an existing ad plan."""

    # --- Shots ---
    @abstractmethod
    def upsert_shots(
        self,
        records: list[dict[str, Any]],
        plan_map: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Upsert shot records and return {external_id: backend_id}."""

    @abstractmethod
    def list_shots_for_plan(self, plan_id: str) -> list[dict[str, Any]]:
        """List all shots for an ad plan ordered by shot_number."""

    @abstractmethod
    def update_shot(self, shot_id: str, updates: dict[str, Any]) -> None:
        """Update fields on an existing shot."""

    @abstractmethod
    def replace_shots_for_plan(self, plan_id: str, shots: list[dict[str, Any]]) -> None:
        """Delete existing shots for a plan and insert the provided shots."""

    # --- Generation Log ---
    @abstractmethod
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
        """Record a pipeline execution event."""
