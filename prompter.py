"""
BLUEPRINT ENGINE v3 - PROMPTER (Phase 2b)
Translates approved commercial scripts into continuous-flow technical prompts:
  1. base_environment_prompt: Frame 0 environment for clean product placement.
  2. target_environment_prompt: Img2Img destination prompt for each sequential shot (A -> B -> C).
  3. motion_prompt: Exact camera dynamics and physics for Wan 2.1 video synthesis.

Implements Approval Gate 2: Halts engine and exports {plan_id}_prompts_review.json.
"""

import os
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent

from db import DB_PATH, get_db_connection
from gemini_client import get_gemini_client, get_gemini_model_name


# 1. Pydantic Schemas for Strict Turn-by-Turn Output
class BaseEnvironment(BaseModel):
    base_environment_prompt: str


class ShotTechnicalPrompts(BaseModel):
    target_environment_prompt: str
    motion_prompt: str


def sync_script_to_db(plan_id: str, db_path: Path = DB_PATH) -> bool:
    """Reads the Phase 2a review file and updates the database with your manual edits."""
    review_path = BASE_DIR / f"{plan_id}_script_review.json"
    if not review_path.exists():
        print(f"No review file found at '{review_path}'. Proceeding with existing DB state.")
        return False

    with open(review_path, "r", encoding="utf-8") as f:
        script_data = json.load(f)

    conn = get_db_connection(db_path)
    with conn:
        for shot in script_data.get("shots", []):
            shot_id = f"{plan_id}_{shot['shot_number']:02d}"
            conn.execute(
                """UPDATE shots 
                   SET narrative_purpose = ?, visual_description = ? 
                   WHERE shot_id = ?""",
                (shot.get("narrative_purpose", ""), shot.get("visual_description", ""), shot_id)
            )
        conn.execute("UPDATE ad_plans SET status = 'script_approved' WHERE plan_id = ?", (plan_id,))
    conn.close()
    print(f"[OK] Successfully synced approved script from '{review_path.name}' to database.")
    return True


def generate_prompts_step_by_step(plan_id: str, db_path: Path = DB_PATH) -> Optional[str]:
    """
    Executes Phase 2b: Multi-turn conversational prompt generation.
    Maintains conversational memory across turns to ensure continuous visual flow (A -> B -> C).
    """
    print(f"\n[PHASE 2b] Starting Sequential Prompt Generation for Plan '{plan_id}'...")

    # 1. Fetch Context from DB
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT b.name as brand_name, b.mood, b.style, b.colors, b.lighting, 
               b.surfaces, b.cameras, b.forbidden, b.notes,
               p.name as product_name, p.category, p.key_feature,
               a.global_image_seed
        FROM ad_plans a
        JOIN products p ON a.product_id = p.product_id
        JOIN brands b ON p.brand_id = b.brand_id
        WHERE a.plan_id = ?
    """, (plan_id,))
    brand_row = cursor.fetchone()

    cursor.execute("""
        SELECT shot_id, shot_number, narrative_purpose, visual_description 
        FROM shots 
        WHERE plan_id = ? 
        ORDER BY shot_number ASC
    """, (plan_id,))
    shots_rows = cursor.fetchall()
    conn.close()

    if not brand_row or not shots_rows:
        raise ValueError(f"Missing data for Plan ID '{plan_id}'. Please ensure script was generated first.")

    seed = brand_row["global_image_seed"] or 42

    # 2. Build Universal System Context
    storyboard_context = "Approved Storyboard:\n"
    for row in shots_rows:
        storyboard_context += f"- Shot {row['shot_number']} [{row['narrative_purpose']}]: {row['visual_description']}\n"

    brand_context = (
        f"Brand: {brand_row['brand_name']}\n"
        f"Mood: {brand_row['mood']}\n"
        f"Style: {brand_row['style']}\n"
        f"Colors: {brand_row['colors']}\n"
        f"Lighting: {brand_row['lighting']}\n"
        f"Surfaces: {brand_row['surfaces']}\n"
        f"Preferred Cameras: {brand_row['cameras']}\n"
        f"Forbidden Elements: {brand_row['forbidden']}\n"
        f"Notes: {brand_row['notes']}\n"
        f"Product: {brand_row['product_name']} ({brand_row['category']})\n"
        f"Key Feature: {brand_row['key_feature']}"
    )

    system_instructions = [
        "You are an expert commercial Director of Photography and AI Cinematographer translating an approved video script into exact technical prompts.",
        "You will be prompted step-by-step. Maintain perfect continuity and seamless visual transition between turns.",
        "",
        "CRITICAL RULES:",
        "1. ASPECT RATIO: Target 9:16 vertical video format (Instagram / TikTok Reels). Composition must feature vertical framing with the product centered and dramatic depth of field.",
        "2. 'base_environment_prompt': Defines the static background and initial placement of the product for Frame 0 (clean, photorealistic, 8k commercial quality, studio lighting).",
        "3. 'target_environment_prompt': Defines the new destination environment the shot transforms into (used for Image-to-Image chaining from the previous frame). Product must remain central and recognizable.",
        "4. 'motion_prompt': Use rich natural language describing fluid camera physics, movement speed, lens feel, and physical dynamics (lighting shifts, particle effects) bridging the start frame to the target frame.",
        "5. NEVER include typography, written words, on-screen text, subtitles, or UI elements.",
        "",
        "Brand & Product DNA:",
        brand_context,
        "",
        "Full Approved Storyboard:",
        storyboard_context
    ]

    # 3. Connect via Centralized Gemini Client
    client = get_gemini_client()
    model_name = get_gemini_model_name()
    print(f"Connecting to Gemini via model '{model_name}'...")

    chat = client.chats.create(
        model=model_name,
        config={
            "system_instruction": "\n".join(system_instructions)
        }
    )

    # 4. Step 1: Base Environment (Frame 0)
    print("\n* Generating Frame 0 (Base Environment)...")
    base_prompt_request = (
        "Analyze the brand context and Opening Storyboard Shot. "
        "Generate the 'base_environment_prompt' to set up Frame 0 for the clean product image."
    )

    try:
        response_base = chat.send_message(
            base_prompt_request,
            config={
                "response_mime_type": "application/json",
                "response_schema": BaseEnvironment,
                "temperature": 0.2,
                "seed": seed
            }
        )
        base_data = json.loads(response_base.text)
    except Exception as e:
        print(f"[ERROR] Failed to generate Base Environment: {e}")
        return None

    master_prompts: Dict[str, Any] = {
        "plan_id": plan_id,
        "global_image_seed": seed,
        "base_environment_prompt": base_data["base_environment_prompt"],
        "shots": []
    }
    print(f"  Base Environment created: {base_data['base_environment_prompt'][:80]}...")

    # 5. Step 2: The Sequential Shot Loop
    for row in shots_rows:
        shot_num = row["shot_number"]
        print(f"* Generating technical prompts for Shot {shot_num} [{row['narrative_purpose']}]...")

        prompt_msg = (
            f"Based on our current environment state, generate the target_environment_prompt "
            f"and motion_prompt for Shot {shot_num} ({row['narrative_purpose']}).\n"
            f"Visual action: {row['visual_description']}"
        )

        shot_data = None
        for attempt in range(3):
            try:
                response_shot = chat.send_message(
                    prompt_msg,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": ShotTechnicalPrompts,
                        "temperature": 0.2,
                        "seed": seed
                    }
                )
                shot_data = json.loads(response_shot.text)
                break
            except Exception as e:
                print(f"  [WARN] Attempt {attempt + 1} failed for Shot {shot_num}: {e}")
                time.sleep(1)

        if not shot_data:
            print(f"[ERROR] Failed to generate prompts for Shot {shot_num} after retries.")
            return None

        master_prompts["shots"].append({
            "shot_id": row["shot_id"],
            "shot_number": shot_num,
            "narrative_purpose": row["narrative_purpose"],
            "visual_description": row["visual_description"],
            "target_environment_prompt": shot_data["target_environment_prompt"],
            "motion_prompt": shot_data["motion_prompt"]
        })
        print(f"  Target: {shot_data['target_environment_prompt'][:60]}...")
        print(f"  Motion: {shot_data['motion_prompt'][:60]}...")

    # 6. Export to review JSON (Approval Gate 2)
    review_path = BASE_DIR / f"{plan_id}_prompts_review.json"
    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(master_prompts, f, indent=4)

    print(f"\n[SUCCESS] Prompts seamlessly generated and saved to '{review_path}'.")

    # 7. Update SQLite Database State
    conn = get_db_connection(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE ad_plans SET base_environment_prompt = ?, status = 'pending_prompt_approval' WHERE plan_id = ?",
                (master_prompts["base_environment_prompt"], plan_id)
            )

            for s in master_prompts["shots"]:
                conn.execute(
                    """UPDATE shots 
                       SET target_environment_prompt = ?, motion_prompt = ?, status = 'prompts_generated'
                       WHERE shot_id = ?""",
                    (s["target_environment_prompt"], s["motion_prompt"], s["shot_id"])
                )

            conn.execute(
                """INSERT INTO generation_log (plan_id, step, status, message)
                   VALUES (?, 'prompt_generation', 'success', 'Phase 2b completed, awaiting user approval')""",
                (plan_id,)
            )
    except sqlite3.Error as e:
        print(f"[ERROR] Database Error: {e}")
    finally:
        conn.close()

    print("\nDatabase state updated. Engine is now PAUSED (Approval Gate 2).")
    print(f"ACTION REQUIRED: Open '{review_path.name}', verify or refine the camera motions and environment transitions, then run:")
    print(f"  python cli.py approve-prompts {plan_id}\n")

    return str(review_path)


def approve_prompts(plan_id: str, db_path: Path = DB_PATH) -> bool:
    """Approval Gate 2: Reads the approved/edited review file and locks prompts into the database."""
    review_path = BASE_DIR / f"{plan_id}_prompts_review.json"
    if not review_path.exists():
        print(f"[ERROR] Review file '{review_path}' not found.")
        return False

    with open(review_path, "r", encoding="utf-8") as f:
        prompts_data = json.load(f)

    conn = get_db_connection(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE ad_plans SET base_environment_prompt = ?, status = 'prompts_approved' WHERE plan_id = ?",
                (prompts_data.get("base_environment_prompt", ""), plan_id)
            )

            for s in prompts_data.get("shots", []):
                conn.execute(
                    """UPDATE shots
                       SET target_environment_prompt = ?, motion_prompt = ?, status = 'prompts_approved'
                       WHERE shot_id = ?""",
                    (s.get("target_environment_prompt", ""), s.get("motion_prompt", ""), s["shot_id"])
                )

            conn.execute(
                """INSERT INTO generation_log (plan_id, step, status, message)
                   VALUES (?, 'prompt_approval', 'approved', 'User approved Phase 2b prompts')""",
                (plan_id,)
            )
        print(f"[SUCCESS] Plan '{plan_id}' prompts approved and locked in database.")
        print("Ready for Phase 3: Continuous Image Generation.")
        return True
    except sqlite3.Error as e:
        print(f"[ERROR] Database sync error: {e}")
        return False
    finally:
        conn.close()


if __name__ == "__main__":
    pass
