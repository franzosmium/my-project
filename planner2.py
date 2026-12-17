import os
import json
import sqlite3
from pathlib import Path
from pydantic import BaseModel
from PIL import Image

BASE_DIR = Path(__file__).parent

from db import DB_PATH
from gemini_client import get_gemini_client, get_gemini_model_name


# Pydantic models mapping directly to your SQLite schema
class Shot(BaseModel):
    shot_number: int
    narrative_purpose: str
    visual_description: str


class AdScript(BaseModel):
    title: str
    target_video_length_seconds: int
    shots: list[Shot]


def get_brand_and_product_data(db_path: str, plan_id: str):
    """Fetches brand DNA and product photo path from the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    query = """
        SELECT b.name as brand_name, b.mood, b.style, b.colors, b.cameras, b.lighting, b.surfaces, b.forbidden, b.notes,
               p.name as product_name, p.category, p.key_feature, p.photo_path
        FROM ad_plans a
        JOIN products p ON a.product_id = p.product_id
        JOIN brands b ON p.brand_id = b.brand_id
        WHERE a.plan_id = ?
    """
    cursor.execute(query, (plan_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise ValueError(f"Plan ID {plan_id} not found or missing brand/product links.")

    brand_dna = f"""
    Brand: {row['brand_name']}
    Mood: {row['mood']}
    Style: {row['style']}
    Colors: {row['colors']}
    Lighting: {row['lighting']}
    Surfaces: {row['surfaces']}
    Preferred Cameras: {row['cameras']}
    Forbidden Elements: {row['forbidden']}
    Notes: {row['notes']}

    Product: {row['product_name']} ({row['category']})
    Key Feature: {row['key_feature']}
    """

    return brand_dna, row['photo_path']


def generate_script(plan_id: str, db_path: str = str(DB_PATH)):
    """Executes Phase 2a: Vision analysis + Commercial Script Generation."""
    print(f"\n[PHASE 2a] Starting Script Generation for Plan '{plan_id}'...")

    # 1. Fetch DB Context
    brand_dna, photo_path = get_brand_and_product_data(db_path, plan_id)

    # 2. Validate and load Product Image for Multimodal Vision
    if not photo_path or not os.path.exists(photo_path):
        raise FileNotFoundError(f"Product image '{photo_path}' not found on disk. Please ensure photo_path is valid.")

    print(f"Loading '{photo_path}' for Gemini Multimodal Vision...")
    try:
        product_image = Image.open(photo_path)
    except Exception as e:
        raise IOError(f"Failed to open product image '{photo_path}': {e}")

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
        product_image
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
            }
        )
    except Exception as e:
        print(f"[ERROR] API Error: {e}")
        return None

    script_data = json.loads(response.text)

    # 6. Export to review JSON (Approval Gate 1)
    review_path = BASE_DIR / f"{plan_id}_script_review.json"
    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(script_data, f, indent=4)

    print(f"\n[SUCCESS] Script saved to '{review_path}'.")

    # 7. Update SQLite Database State
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    try:
        # Update ad plan status
        cursor.execute("UPDATE ad_plans SET status = 'pending_script_approval' WHERE plan_id = ?", (plan_id,))

        # Clear existing shots if this is a regeneration
        cursor.execute("DELETE FROM shots WHERE plan_id = ?", (plan_id,))

        # Insert new shots
        for shot in script_data['shots']:
            shot_id = f"{plan_id}_{shot['shot_number']:02d}"
            cursor.execute(
                """INSERT INTO shots (shot_id, plan_id, shot_number, narrative_purpose, visual_description, status) 
                   VALUES (?, ?, ?, ?, ?, 'planned')""",
                (shot_id, plan_id, shot['shot_number'], shot['narrative_purpose'], shot['visual_description'])
            )
        conn.commit()
    except sqlite3.Error as e:
        print(f"[ERROR] Database Error: {e}")
    finally:
        conn.close()

    print("\nDatabase state updated. Engine is now PAUSED (Approval Gate 1).")
    print(f"ACTION REQUIRED: Open '{review_path}', review the script, make edits if needed, then run:")
    print(f"  python cli.py approve-script {plan_id}\n")

    return str(review_path)


if __name__ == "__main__":
    pass
