"""
BLUEPRINT ENGINE v3 - PROMPTER (Phase 2b)
Translates approved commercial scripts into continuous-flow technical prompts:
  1. base_environment_prompt: Frame 0 environment for clean product placement.
  2. target_environment_prompt: Img2Img destination prompt for each sequential shot (A -> B -> C).
  3. motion_prompt: Exact camera dynamics and physics for Wan 2.1 video synthesis.

Implements Approval Gate 2: Halts engine and exports {plan_id}_prompts_review.json.
"""

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from gemini_client import get_gemini_client, get_gemini_model_name
from storage import StorageBackend, resolve_storage

BASE_DIR = Path(__file__).parent


# 1. Pydantic Schemas for Strict Turn-by-Turn Output
class BaseEnvironment(BaseModel):
    base_environment_prompt: str


class ShotTechnicalPrompts(BaseModel):
    target_environment_prompt: str
    motion_prompt: str


def sync_script_to_db(
    plan_id: str,
    db_path: Path | None = None,
    storage: StorageBackend | None = None,
) -> bool:
    """Reads the Phase 2a review file and updates storage with manual edits."""
    review_path = BASE_DIR / f"{plan_id}_script_review.json"
    if not review_path.exists():
        print(f"No review file found at '{review_path}'. Proceeding with existing DB state.")
        return False

    with open(review_path, "r", encoding="utf-8") as f:
        script_data = json.load(f)

    store = resolve_storage(storage=storage, db_path=db_path)
    for shot in script_data.get("shots", []):
        shot_id = f"{plan_id}_{shot['shot_number']:02d}"
        store.update_shot(
            shot_id,
            {
                "narrative_purpose": shot.get("narrative_purpose", ""),
                "visual_description": shot.get("visual_description", ""),
            },
        )
    store.update_ad_plan(plan_id, {"status": "script_approved"})
    print(f"[OK] Successfully synced approved script from '{review_path.name}' to storage.")
    return True


def generate_prompts_step_by_step(
    plan_id: str,
    db_path: Path | None = None,
    storage: StorageBackend | None = None,
) -> str | None:
    """
    Executes Phase 2b: Multi-turn conversational prompt generation.
    Maintains conversational memory across turns to ensure continuous visual flow (A -> B -> C).
    """
    print(f"\n[PHASE 2b] Starting Sequential Prompt Generation for Plan '{plan_id}'...")
    store = resolve_storage(storage=storage, db_path=db_path)

    # 1. Fetch Context from StorageBackend
    plan = store.get_ad_plan(plan_id)
    product = store.get_product(plan["product_id"]) if plan and plan.get("product_id") else None
    brand = store.get_brand(product["brand_id"]) if product and product.get("brand_id") else None
    shots_rows = store.list_shots_for_plan(plan_id)

    if not plan or not product or not brand or not shots_rows:
        raise ValueError(
            f"Missing data for Plan ID '{plan_id}'. Please ensure script was generated first."
        )

    seed = plan.get("global_image_seed") or 42

    # 2. Build Universal System Context
    storyboard_context = "Approved Storyboard:\n"
    for row in shots_rows:
        storyboard_context += (
            f"- Shot {row['shot_number']} [{row['narrative_purpose']}]: {row['visual_description']}\n"
        )

    brand_context = (
        f"Brand: {brand['name']}\n"
        f"Mood: {brand.get('mood', '')}\n"
        f"Style: {brand.get('style', '')}\n"
        f"Colors: {brand.get('colors', '')}\n"
        f"Lighting: {brand.get('lighting', '')}\n"
        f"Surfaces: {brand.get('surfaces', '')}\n"
        f"Preferred Cameras: {brand.get('cameras', '')}\n"
        f"Forbidden Elements: {brand.get('forbidden', '')}\n"
        f"Notes: {brand.get('notes', '')}\n"
        f"Product: {product['name']} ({product.get('category', '')})\n"
        f"Key Feature: {product.get('key_feature', '')}"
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
        storyboard_context,
    ]

    # 3. Connect via Centralized Gemini Client
    client = get_gemini_client()
    model_name = get_gemini_model_name()
    print(f"Connecting to Gemini via model '{model_name}'...")

    chat = client.chats.create(
        model=model_name,
        config={"system_instruction": "\n".join(system_instructions)},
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
                "seed": seed,
            },
        )
        base_data = json.loads(response_base.text)
    except Exception as e:
        raise RuntimeError(f"Gemini could not generate the base environment: {e}") from e

    master_prompts: dict[str, Any] = {
        "plan_id": plan_id,
        "global_image_seed": seed,
        "base_environment_prompt": base_data["base_environment_prompt"],
        "shots": [],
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
                        "seed": seed,
                    },
                )
                shot_data = json.loads(response_shot.text)
                break
            except Exception as e:  # noqa: BLE001 - Retry Gemini client or response errors.
                print(f"  [WARN] Attempt {attempt + 1} failed for Shot {shot_num}: {e}")
                time.sleep(1)

        if not shot_data:
            print(f"[ERROR] Failed to generate prompts for Shot {shot_num} after retries.")
            return None

        master_prompts["shots"].append(
            {
                "shot_id": row["shot_id"],
                "shot_number": shot_num,
                "narrative_purpose": row["narrative_purpose"],
                "visual_description": row["visual_description"],
                "target_environment_prompt": shot_data["target_environment_prompt"],
                "motion_prompt": shot_data["motion_prompt"],
            }
        )
        print(f"  Target: {shot_data['target_environment_prompt'][:60]}...")
        print(f"  Motion: {shot_data['motion_prompt'][:60]}...")

    # 6. Export to review JSON (Approval Gate 2)
    review_path = BASE_DIR / f"{plan_id}_prompts_review.json"
    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(master_prompts, f, indent=4)

    print(f"\n[SUCCESS] Prompts seamlessly generated and saved to '{review_path}'.")

    # 7. Update Storage Backend State
    for s in master_prompts["shots"]:
        store.update_shot(
            s["shot_id"],
            {
                "target_environment_prompt": s["target_environment_prompt"],
                "motion_prompt": s["motion_prompt"],
                "status": "prompts_generated",
            },
        )
    store.update_ad_plan(
        plan_id,
        {
            "base_environment_prompt": master_prompts["base_environment_prompt"],
            "status": "pending_prompt_approval",
        },
    )
    store.log_generation(
        plan_id=plan_id,
        step="prompt_generation",
        status="success",
        message="Phase 2b completed, awaiting user approval",
    )

    print("\nDatabase state updated. Engine is now PAUSED (Approval Gate 2).")
    print(
        f"ACTION REQUIRED: Open '{review_path.name}', verify or refine the camera motions and environment transitions, then run:"
    )
    print(f"  python cli.py approve-prompts {plan_id}\n")

    return str(review_path)


def approve_prompts(
    plan_id: str,
    db_path: Path | None = None,
    storage: StorageBackend | None = None,
) -> bool:
    """Approval Gate 2: Reads the approved/edited review file and locks prompts into storage."""
    review_path = BASE_DIR / f"{plan_id}_prompts_review.json"
    if not review_path.exists():
        print(f"[ERROR] Review file '{review_path}' not found.")
        return False

    with open(review_path, "r", encoding="utf-8") as f:
        prompts_data = json.load(f)

    store = resolve_storage(storage=storage, db_path=db_path)
    try:
        for s in prompts_data.get("shots", []):
            store.update_shot(
                s["shot_id"],
                {
                    "target_environment_prompt": s.get("target_environment_prompt", ""),
                    "motion_prompt": s.get("motion_prompt", ""),
                    "status": "prompts_approved",
                },
            )
        store.update_ad_plan(
            plan_id,
            {
                "base_environment_prompt": prompts_data.get("base_environment_prompt", ""),
                "status": "prompts_approved",
            },
        )
        store.log_generation(
            plan_id=plan_id,
            step="prompt_approval",
            status="approved",
            message="User approved Phase 2b prompts",
        )
        print(f"[SUCCESS] Plan '{plan_id}' prompts approved and locked in storage.")
        print("Ready for Phase 3: Continuous Image Generation.")
        return True
    except Exception as e:  # noqa: BLE001 - Report failure from either storage backend.
        print(f"[ERROR] Storage sync error: {e}")
        return False


if __name__ == "__main__":
    pass
