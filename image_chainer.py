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

import base64
import time
from pathlib import Path
from typing import Any

from PIL import Image

from gemini_client import get_gemini_client, get_gemini_image_model_name
from storage import StorageBackend, resolve_storage

BASE_DIR = Path(__file__).parent
OUTPUT_BASE_DIR = BASE_DIR / "data" / "images"


def _extract_image_bytes(response) -> bytes | None:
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
            if isinstance(data, str):
                return base64.b64decode(data)

    return None


def generate_chained_image(
    client,
    model_name: str,
    input_image_path: Path,
    prompt: str,
    aspect_ratio: str = "9:16",
    max_retries: int = 4,
) -> bytes | None:
    """
    Performs an Img2Img transformation using Gemini Multimodal Image Generation.
    Passes the input image and transformation prompt to generate the next frame in the chain.
    """
    if not input_image_path.exists():
        raise FileNotFoundError(f"Source image '{input_image_path}' does not exist.")

    try:
        source_img = Image.open(input_image_path)
    except OSError as e:
        raise OSError(f"Could not open source image '{input_image_path}': {e}") from e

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
                contents=contents,
            )
            img_bytes = _extract_image_bytes(response)
            if img_bytes:
                time.sleep(10)
                return img_bytes
            print(f"  [WARN] Attempt {attempt + 1}: No image data in response. Retrying...")
            time.sleep(5)
        except Exception as e:  # noqa: BLE001 - Retry Gemini client or response errors.
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait_time = 25 * (attempt + 1)
                print(
                    f"  [RATE-LIMIT] Quota hit. Pausing {wait_time}s for quota window to reset (Attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_time)
            else:
                print(f"  [WARN] Attempt {attempt + 1} failed: {e}")
                time.sleep(3 * (attempt + 1))

    return None


def run_image_chaining(
    plan_id: str,
    force_regenerate: bool = False,
    db_path: Path | None = None,
    storage: StorageBackend | None = None,
) -> dict[str, Any]:
    """
    Executes Phase 3: Continuous Image Generation Chaining for the specified ad plan.
    """
    print("\n============================================================")
    print(f"[PHASE 3] Starting Continuous Image Chaining for Plan '{plan_id}'")
    print("============================================================")

    store = resolve_storage(storage=storage, db_path=db_path)

    # 1. Fetch Plan and Product context from StorageBackend
    plan_row = store.get_ad_plan(plan_id)
    if not plan_row:
        raise ValueError(f"Plan ID '{plan_id}' not found.")

    product_row = (
        store.get_product(plan_row["product_id"])
        if plan_row.get("product_id")
        else None
    )
    if not product_row:
        raise ValueError(f"Product for Plan '{plan_id}' not found.")

    shots_rows = store.list_shots_for_plan(plan_id)
    if not shots_rows:
        raise ValueError(f"No shots found for Plan '{plan_id}'. Run Phase 2 first.")

    aspect_ratio = plan_row.get("aspect_ratio") or "9:16"
    base_prompt = plan_row.get("base_environment_prompt")
    product_photo_path = (
        Path(product_row["photo_path"]) if product_row.get("photo_path") else None
    )

    if not product_photo_path or not product_photo_path.exists():
        raise FileNotFoundError(
            f"Clean product photo '{product_photo_path}' not found on disk."
        )

    if not base_prompt:
        raise ValueError(
            "Plan has no 'base_environment_prompt'. Please run and approve Phase 2b first."
        )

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
            "Studio product photography, high-end commercial quality, centered product framing."
        )
        img_bytes = generate_chained_image(
            client=client,
            model_name=image_model,
            input_image_path=product_photo_path,
            prompt=prompt_f0,
            aspect_ratio=aspect_ratio,
        )
        if not img_bytes:
            raise RuntimeError("Failed to generate Frame 0 after retries.")

        with open(frame_0_path, "wb") as f:
            f.write(img_bytes)
        print(f"[OK] Frame 0 generated and saved to '{frame_0_path.name}' ({len(img_bytes):,} bytes).")

    # 5. Continuous Chaining Loop (A -> B -> C -> ...)
    previous_end_frame_path = frame_0_path
    rendered_shots: list[dict[str, Any]] = []

    for row in shots_rows:
        shot_num = row["shot_number"]
        shot_id = row["shot_id"]
        target_prompt = row.get("target_environment_prompt")

        if not target_prompt:
            raise ValueError(f"Shot #{shot_num} ({shot_id}) has no 'target_environment_prompt'.")

        start_path = previous_end_frame_path
        end_path = plan_img_dir / f"{plan_id}_shot_{shot_num:02d}_end.png"

        print(f"\n--- Processing Shot #{shot_num} ({shot_id}) [{row.get('narrative_purpose', '')}] ---")
        print(f"  Start Frame: '{start_path.name}'")

        if end_path.exists() and not force_regenerate:
            print(f"  [RESUME] End Frame '{end_path.name}' already exists. Skipping.")
        else:
            print("  Chaining Img2Img -> End Frame...")
            chain_prompt = (
                f"Transform this exact scene and environment into:\n"
                f"{target_prompt}\n"
                "Product must remain central, recognizable, and seamlessly integrated."
            )
            end_bytes = generate_chained_image(
                client=client,
                model_name=image_model,
                input_image_path=start_path,
                prompt=chain_prompt,
                aspect_ratio=aspect_ratio,
            )
            if not end_bytes:
                raise RuntimeError(f"Failed to generate End Frame for Shot #{shot_num}.")

            with open(end_path, "wb") as f:
                f.write(end_bytes)
            print(f"  [OK] Rendered End Frame: '{end_path.name}' ({len(end_bytes):,} bytes)")

        # Update storage state for this shot immediately
        store.update_shot(
            shot_id,
            {
                "start_frame_path": str(start_path),
                "end_frame_path": str(end_path),
                "status": "frames_generated",
            },
        )

        rendered_shots.append(
            {
                "shot_id": shot_id,
                "shot_number": shot_num,
                "start_frame_path": str(start_path),
                "end_frame_path": str(end_path),
            }
        )

        previous_end_frame_path = end_path

    # Update overall Plan state
    store.update_ad_plan(plan_id, {"status": "frames_generated"})
    store.log_generation(
        plan_id=plan_id,
        step="image_generation",
        status="success",
        message=f"Successfully generated {len(rendered_shots)} chained keyframes",
    )

    print("\n============================================================")
    print(f"[SUCCESS] Phase 3 Complete: All {len(rendered_shots)} shot keyframes generated!")
    print(f"All frames saved in: '{plan_img_dir}'")
    print(f"Database status updated: plan '{plan_id}' is now 'frames_generated'.")
    print("============================================================\n")

    return {
        "plan_id": plan_id,
        "frame_0": str(frame_0_path),
        "shots": rendered_shots,
    }


if __name__ == "__main__":
    pass
