import os
import json
from pathlib import Path
from pydantic import BaseModel
from PIL import Image

from gemini_client import get_gemini_client, get_gemini_model_name
from storage import StorageBackend, resolve_storage

BASE_DIR = Path(__file__).parent


# Pydantic models mapping directly to your SQLite schema
class Shot(BaseModel):
    shot_number: int
    narrative_purpose: str
    visual_description: str


class AdScript(BaseModel):
    title: str
    target_video_length_seconds: int
    shots: list[Shot]


def get_brand_and_product_data(
    plan_id: str,
    storage: StorageBackend | None = None,
    db_path: str | None = None,
):
    """Fetches brand DNA and product photo path via the configured StorageBackend."""
    store = resolve_storage(storage=storage, db_path=db_path)

    plan = store.get_ad_plan(plan_id)
    if not plan:
        raise ValueError(f"Plan ID {plan_id} not found or missing brand/product links.")

    product = store.get_product(plan["product_id"]) if plan.get("product_id") else None
    brand = (
        store.get_brand(product["brand_id"])
        if product and product.get("brand_id")
        else None
    )
    if not product or not brand:
        raise ValueError(f"Plan ID {plan_id} not found or missing brand/product links.")

    brand_dna = f"""
    Brand: {brand['name']}
    Mood: {brand.get('mood', '')}
    Style: {brand.get('style', '')}
    Colors: {brand.get('colors', '')}
    Lighting: {brand.get('lighting', '')}
    Surfaces: {brand.get('surfaces', '')}
    Preferred Cameras: {brand.get('cameras', '')}
    Forbidden Elements: {brand.get('forbidden', '')}
    Notes: {brand.get('notes', '')}

    Product: {product['name']} ({product.get('category', '')})
    Key Feature: {product.get('key_feature', '')}
    """

    return brand_dna, product.get("photo_path", "")


def generate_script(
    plan_id: str,
    db_path: str | None = None,
    storage: StorageBackend | None = None,
):
    """Executes Phase 2a: Vision analysis + Commercial Script Generation."""
    print(f"\n[PHASE 2a] Starting Script Generation for Plan '{plan_id}'...")
    store = resolve_storage(storage=storage, db_path=db_path)

    # 1. Fetch Storage Context
    brand_dna, photo_path = get_brand_and_product_data(plan_id, storage=store)

    # 2. Validate and load Product Image for Multimodal Vision
    if not photo_path or not os.path.exists(photo_path):
        raise FileNotFoundError(
            f"Product image '{photo_path}' not found on disk. Please ensure photo_path is valid."
        )

    print(f"Loading '{photo_path}' for Gemini Multimodal Vision...")
    try:
        product_image = Image.open(photo_path)
    except OSError as e:
        raise OSError(f"Failed to open product image '{photo_path}': {e}") from e

    # 3. Prepare Safe Instructions
    system_instructions = """
    You are an expert commercial director. Based on the provided product image and Brand DNA, 
    write a high-converting, visually striking video ad script. 

    CRITICAL RULES:
    1. The video must have a continuous visual flow where the end of one shot naturally transitions into the start of the next.
    2. Do NOT include any written text, typography, or UI overlays in the visual descriptions. Focus strictly on lighting, environment, and physical product presentation.
    3. The product must remain the central focal point throughout the environmental transitions.
    """

    # 4. Assemble the payload cleanly with PIL Image
    contents = [
        system_instructions,
        "Here is the Brand DNA and Product context:",
        brand_dna,
        "Here is the clean product reference image:",
        product_image,
    ]

    # 5. Connect via Centralized Gemini Client
    client = get_gemini_client()
    model_name = get_gemini_model_name()
    print(f"Generating script using model '{model_name}'...")

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config={
                "response_mime_type": "application/json",
                "response_schema": AdScript,
                "temperature": 0.7,
            },
        )
    except Exception as e:
        raise RuntimeError(f"Gemini script generation failed: {e}") from e

    script_data = json.loads(response.text)

    # 6. Export to review JSON (Approval Gate 1)
    review_path = BASE_DIR / f"{plan_id}_script_review.json"
    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(script_data, f, indent=4)

    print(f"\n[SUCCESS] Script saved to '{review_path}'.")

    # 7. Update Storage Backend State
    shots_payload = [
        {
            "shot_id": f"{plan_id}_{shot['shot_number']:02d}",
            "plan_id": plan_id,
            "shot_number": shot["shot_number"],
            "narrative_purpose": shot["narrative_purpose"],
            "visual_description": shot["visual_description"],
            "status": "planned",
        }
        for shot in script_data["shots"]
    ]
    store.replace_shots_for_plan(plan_id, shots_payload)
    store.update_ad_plan(plan_id, {"status": "pending_script_approval"})

    print("\nDatabase state updated. Engine is now PAUSED (Approval Gate 1).")
    print(
        f"ACTION REQUIRED: Open '{review_path}', review the script, make edits if needed, then run:"
    )
    print(f"  python cli.py approve-script {plan_id}\n")

    return str(review_path)


if __name__ == "__main__":
    pass
