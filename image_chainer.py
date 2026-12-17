"""
BLUEPRINT ENGINE v3 - IMAGE CHAINER (Phase 3)
Continuous Image-to-Image (Img2Img) Chaining Pipeline:
  - Frame 0: Clean product photo + base_environment_prompt -> Initial scene.
  - Shot 1: Frame 0 (Start) -> target_environment_prompt -> Shot 1 End Frame.
  - Shot 2: Shot 1 End (Start) -> target_environment_prompt -> Shot 2 End Frame.
  - Shot 3: Shot 2 End (Start) -> target_environment_prompt -> Shot 3 End Frame.
  ...
  - Shot N: Shot (N-1) End (Start) -> target_environment_prompt -> Shot N End Frame.

Guarantees 100% continuous visual flow (A -> B -> C -> ...) and zero prompt redundancy.
Supports idempotency and failure resumption: skips frames already rendered.
"""

import os
import io
import time
import sqlite3
from pathlib import Path
from typing import Optional, Dict, Any, List
from PIL import Image

BASE_DIR = Path(__file__).parent
OUTPUT_BASE_DIR = BASE_DIR / "data" / "images"

from db import DB_PATH, get_db_connection
from gemini_client import get_gemini_client, get_gemini_image_model_name


def _extract_image_bytes(response) -> Optional[bytes]:
    """Extracts raw image bytes from Gemini response parts."""
    if not response or not hasattr(response, "candidates") or not response.candidates:
        return None

    candidate = response.candidates[0]
    if not hasattr(candidate, "content") or not candidate.content or not candidate.content.parts:
        return None

    for part in candidate.content.parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data and hasattr(inline_data, "data"):
            data = inline_data.data
            if isinstance(data, bytes):
                return data
            elif isinstance(data, str):
                import base64
                return base64.b64decode(data)

    return None


def generate_chained_image(
    client,
    model_name: str,
    input_image_path: Path,
    prompt: str,
    aspect_ratio: str = "9:16",
    max_retries: int = 4
) -> Optional[bytes]:
    """
    Performs an Img2Img transformation using Gemini Multimodal Image Generation.
    Passes the input image and transformation prompt to generate the next frame in the chain.
    """
    if not input_image_path.exists():
        raise FileNotFoundError(f"Source image '{input_image_path}' does not exist.")

    try:
        source_img = Image.open(input_image_path)
    except Exception as e:
        raise IOError(f"Could not open source image '{input_image_path}': {e}")

    # Structured prompt enforcing vertical aspect ratio and product fidelity
    full_prompt = (
        f"Target Aspect Ratio: {aspect_ratio} vertical video (Instagram / TikTok Reels format).\n"
        f"Seamless Continuous Transition:\n"
        f"{prompt.strip()}\n\n"
        "Maintain absolute product identity, correct materials, textures, and crisp 8k commercial quality."
    )

    contents = [source_img, full_prompt]

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents
            )
            img_bytes = _extract_image_bytes(response)
            if img_bytes:
                # Add a brief 10s cooldown to respect API rate limits (RPM)
                time.sleep(10)
                return img_bytes
            print(f"  [WARN] Attempt {attempt + 1}: No image data in response. Retrying...")
            time.sleep(5)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait_time = 25 * (attempt + 1)
                print(f"  [RATE-LIMIT] Quota hit. Pausing {wait_time}s for quota window to reset (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"  [WARN] Attempt {attempt + 1} failed: {e}")
                time.sleep(3 * (attempt + 1))

    return None


def run_image_chaining(plan_id: str, force_regenerate: bool = False, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Executes Phase 3: Continuous Image Generation Chaining for the specified ad plan.
    """
    print(f"\n============================================================")
    print(f"[PHASE 3] Starting Continuous Image Chaining for Plan '{plan_id}'")
    print(f"============================================================")

    # 1. Fetch Plan and Product context from SQLite
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT a.plan_id, a.product_id, a.base_environment_prompt, a.global_image_seed, 
               a.aspect_ratio, a.status,
               p.name as product_name, p.photo_path
        FROM ad_plans a
        JOIN products p ON a.product_id = p.product_id
        WHERE a.plan_id = ?
    """, (plan_id,))
    plan_row = cursor.fetchone()

    cursor.execute("""
        SELECT shot_id, shot_number, narrative_purpose, visual_description, 
               target_environment_prompt, start_frame_path, end_frame_path, status
        FROM shots
        WHERE plan_id = ?
        ORDER BY shot_number ASC
    """, (plan_id,))
    shots_rows = cursor.fetchall()
    conn.close()

    if not plan_row:
        raise ValueError(f"Plan ID '{plan_id}' not found.")
    if not shots_rows:
        raise ValueError(f"No shots found for Plan '{plan_id}'. Run Phase 2 first.")

    aspect_ratio = plan_row["aspect_ratio"] or "9:16"
    base_prompt = plan_row["base_environment_prompt"]
    product_photo_path = Path(plan_row["photo_path"]) if plan_row["photo_path"] else None

    if not product_photo_path or not product_photo_path.exists():
        raise FileNotFoundError(f"Clean product photo '{product_photo_path}' not found on disk.")

    if not base_prompt:
        raise ValueError("Plan has no 'base_environment_prompt'. Please run and approve Phase 2b first.")

    # 2. Setup Output Directories
    plan_img_dir = OUTPUT_BASE_DIR / plan_id
    plan_img_dir.mkdir(parents=True, exist_ok=True)

    # 3. Initialize Gemini Image Client
    client = get_gemini_client()
    image_model = get_gemini_image_model_name()
    print(f"Using Image Model: '{image_model}' (Aspect Ratio: {aspect_ratio})")
    print(f"Images Output Directory: '{plan_img_dir}'\n")

    # 4. Generate Frame 0 (Initial Base Environment from Product Photo)
    frame_0_path = plan_img_dir / f"{plan_id}_frame_00.png"
    if frame_0_path.exists() and not force_regenerate:
        print(f"[RESUME] Frame 0 already exists at '{frame_0_path.name}'. Skipping generation.")
    else:
        print(f"[*] Generating Frame 0 (Base Environment) from '{product_photo_path.name}'...")
        prompt_f0 = (
            f"Place this exact clean product into the following base environment scene:\n"
            f"{base_prompt}\n"
            f"Studio product photography, high-end commercial quality, centered product framing."
        )
        img_bytes = generate_chained_image(
            client=client,
            model_name=image_model,
            input_image_path=product_photo_path,
            prompt=prompt_f0,
            aspect_ratio=aspect_ratio
        )
        if not img_bytes:
            raise RuntimeError("Failed to generate Frame 0 after retries.")

        with open(frame_0_path, "wb") as f:
            f.write(img_bytes)
        print(f"[OK] Frame 0 generated and saved to '{frame_0_path.name}' ({len(img_bytes):,} bytes).")

    # 5. Continuous Chaining Loop (A -> B -> C -> ...)
    previous_end_frame_path = frame_0_path
    rendered_shots: List[Dict[str, Any]] = []

    conn = get_db_connection(db_path)
    try:
        for row in shots_rows:
            shot_num = row["shot_number"]
            shot_id = row["shot_id"]
            target_prompt = row["target_environment_prompt"]

            if not target_prompt:
                raise ValueError(f"Shot #{shot_num} ({shot_id}) has no 'target_environment_prompt'.")

            start_path = previous_end_frame_path
            end_path = plan_img_dir / f"{plan_id}_shot_{shot_num:02d}_end.png"

            print(f"\n--- Processing Shot #{shot_num} ({shot_id}) [{row['narrative_purpose']}] ---")
            print(f"  Start Frame: '{start_path.name}'")

            if end_path.exists() and not force_regenerate:
                print(f"  [RESUME] End Frame '{end_path.name}' already exists. Skipping.")
            else:
                print(f"  Chaining Img2Img -> End Frame...")
                chain_prompt = (
                    f"Transform this exact scene and environment into:\n"
                    f"{target_prompt}\n"
                    f"Product must remain central, recognizable, and seamlessly integrated."
                )
                end_bytes = generate_chained_image(
                    client=client,
                    model_name=image_model,
                    input_image_path=start_path,
                    prompt=chain_prompt,
                    aspect_ratio=aspect_ratio
                )
                if not end_bytes:
                    raise RuntimeError(f"Failed to generate End Frame for Shot #{shot_num}.")

                with open(end_path, "wb") as f:
                    f.write(end_bytes)
                print(f"  [OK] Rendered End Frame: '{end_path.name}' ({len(end_bytes):,} bytes)")

            # Update SQLite state for this shot immediately
            with conn:
                conn.execute("""
                    UPDATE shots
                    SET start_frame_path = ?, end_frame_path = ?, status = 'frames_generated'
                    WHERE shot_id = ?
                """, (str(start_path), str(end_path), shot_id))

            rendered_shots.append({
                "shot_id": shot_id,
                "shot_number": shot_num,
                "start_frame_path": str(start_path),
                "end_frame_path": str(end_path)
            })

            # Next shot's starting point is THIS shot's end point (Continuous Chaining!)
            previous_end_frame_path = end_path

        # Update overall Plan state
        with conn:
            conn.execute("""
                UPDATE ad_plans
                SET status = 'frames_generated'
                WHERE plan_id = ?
            """, (plan_id,))

            conn.execute("""
                INSERT INTO generation_log (plan_id, step, status, message)
                VALUES (?, 'image_generation', 'success', ?)
            """, (plan_id, f"Successfully generated {len(rendered_shots)} chained keyframes"))

    finally:
        conn.close()

    print(f"\n============================================================")
    print(f"[SUCCESS] Phase 3 Complete: All {len(rendered_shots)} shot keyframes generated!")
    print(f"All frames saved in: '{plan_img_dir}'")
    print(f"Database status updated: plan '{plan_id}' is now 'frames_generated'.")
    print(f"============================================================\n")

    return {
        "plan_id": plan_id,
        "frame_0": str(frame_0_path),
        "shots": rendered_shots
    }


if __name__ == "__main__":
    pass
