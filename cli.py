"""
BLUEPRINT ENGINE v3 - CLI
Command Line Interface for the music-first ad generation engine.
"""

import sys
import click
import json
from pathlib import Path

# Add blueprint_engine_v3 to path
sys.path.insert(0, str(Path(__file__).parent))

import db
from db import DB_PATH
import planner2
import prompter
import image_chainer
import video_synthesizer


@click.group()
def cli():
    """Blueprint Engine v3 — Fast AI Beauty Ad Production."""
    pass


@cli.command("init")
def init_cmd():
    """Initialize the local SQLite database."""
    db.init_db()
    click.echo("[OK] Blueprint Engine v3 database initialized at data/blueprint.db")


@cli.command("add-brand")
@click.option("--name", prompt="Brand Name", help="Name of the brand")
@click.option("--mood", prompt="Brand Mood (e.g. luxury, sensual)", default="", help="Brand mood")
@click.option("--style", prompt="Brand Style (e.g. cinematic, minimalist)", default="", help="Visual style")
@click.option("--colors", prompt="Brand Colors (e.g. gold, cream, #111)", default="", help="Color palette")
@click.option("--cameras", prompt="Preferred Camera Movements (e.g. push_in, slow_orbit)", default="", help="Camera style")
@click.option("--forbidden", prompt="Forbidden Elements (e.g. no hands, no text)", default="", help="Exclusions")
@click.option("--notes", prompt="Additional Notes for AI", default="", help="General brief")
def add_brand_cmd(name, mood, style, colors, cameras, forbidden, notes):
    """Add a new brand profile."""
    brand_id = db.create_brand({
        "name": name,
        "mood": mood,
        "style": style,
        "colors": colors,
        "cameras": cameras,
        "forbidden": forbidden,
        "notes": notes
    })
    click.echo(f"[OK] Created brand: {brand_id} ({name})")


@cli.command("list-brands")
def list_brands_cmd():
    """List all registered brands."""
    brands = db.list_brands()
    if not brands:
        click.echo("No brands found. Run 'python cli.py add-brand' to create one.")
        return
    click.echo(f"\nRegistered Brands ({len(brands)}):")
    for b in brands:
        click.echo(f"  * [{b['brand_id']}] {b['name']} -- Mood: {b.get('mood') or 'N/A'}")


@cli.command("add-product")
@click.argument("brand_id")
@click.option("--name", prompt="Product Name", help="Name of the product")
@click.option("--category", prompt="Category (e.g. lipstick, serum)", default="", help="Category")
@click.option("--key-feature", prompt="Key Feature (e.g. 24h hydrating)", default="", help="Key feature")
@click.option("--color", prompt="Product Color/Shade", default="", help="Product shade/color")
@click.option("--photo", prompt="Path to product photo", default="", help="Path to primary photo")
def add_product_cmd(brand_id, name, category, key_feature, color, photo):
    """Add a product linked to a brand."""
    brand = db.get_brand(brand_id)
    if not brand:
        click.echo(f"[ERROR] Brand '{brand_id}' not found.")
        return

    prod_id = db.create_product({
        "brand_id": brand_id,
        "name": name,
        "category": category,
        "key_feature": key_feature,
        "color": color,
        "photo_path": photo
    })
    click.echo(f"[OK] Created product: {prod_id} ({name}) linked to {brand_id}")


@cli.command("list-products")
@click.option("--brand", default=None, help="Filter by brand ID")
def list_products_cmd(brand):
    """List all registered products."""
    products = db.list_products(brand_id=brand)
    if not products:
        click.echo("No products found.")
        return
    click.echo(f"\nRegistered Products ({len(products)}):")
    for p in products:
        click.echo(f"  * [{p['product_id']}] {p['name']} (Brand: {p['brand_id']}) -- Category: {p.get('category') or 'N/A'}")


@cli.command("generate-script")
@click.argument("product_id")
@click.option("--seed", default=None, type=int, help="Optional image seed lock")
def generate_script_cmd(product_id, seed):
    """Phase 2a: Generate script narrative and export for review (Approval Gate 1)."""
    product = db.get_product(product_id)
    if not product:
        click.echo(f"[ERROR] Product '{product_id}' not found.")
        return

    brand = db.get_brand(product["brand_id"])
    if not brand:
        click.echo(f"[ERROR] Linked brand '{product['brand_id']}' not found.")
        return

    # Create new ad_plan record in SQLite
    plan_id = db.create_ad_plan({
        "product_id": product_id,
        "global_image_seed": seed,
        "status": "generating_script"
    })

    try:
        review_file = planner2.generate_script(plan_id=plan_id)
        if review_file:
            click.echo(f"[OK] Script review file created: {review_file}")
            click.echo(f"[PAUSED] Inspect or edit the JSON, then run: python cli.py approve-script {plan_id}")
    except Exception as e:
        click.echo(f"[ERROR] Script generation failed: {e}")


@cli.command("plan-ad")
@click.argument("product_id")
@click.option("--seed", default=None, type=int, help="Optional image seed lock")
def plan_ad_alias(product_id, seed):
    """Alias for generate-script."""
    generate_script_cmd.callback(product_id, seed)


@cli.command("approve-script")
@click.argument("plan_id")
def approve_script_cmd(plan_id):
    """Approval Gate 1: Approve edited script and sync changes back to database."""
    review_path = Path(__file__).parent / f"{plan_id}_script_review.json"
    if not review_path.exists():
        click.echo(f"[ERROR] Review file '{review_path}' not found.")
        return

    with open(review_path, "r", encoding="utf-8") as f:
        script_data = json.load(f)

    # Sync any edits back to the shots table
    shots = script_data.get("shots", [])
    conn = db.get_db_connection()
    with conn:
        conn.execute("DELETE FROM shots WHERE plan_id = ?", (plan_id,))
        for s in shots:
            shot_id = f"{plan_id}_{s['shot_number']:02d}"
            conn.execute(
                """INSERT INTO shots (shot_id, plan_id, shot_number, narrative_purpose, visual_description, status)
                   VALUES (?, ?, ?, ?, ?, 'script_approved')""",
                (shot_id, plan_id, s["shot_number"], s["narrative_purpose"], s["visual_description"])
            )
        conn.execute("UPDATE ad_plans SET status = 'script_approved' WHERE plan_id = ?", (plan_id,))
    conn.close()

    click.echo(f"[SUCCESS] Plan '{plan_id}' script approved with {len(shots)} shots!")
    click.echo(f"Ready for Phase 2b: Prompt Generation. Run: python cli.py generate-prompts {plan_id}")


@cli.command("generate-prompts")
@click.argument("plan_id")
def generate_prompts_cmd(plan_id):
    """Phase 2b: Generate Frame 0 base prompt and sequential shot prompts (Approval Gate 2)."""
    plan = db.get_ad_plan(plan_id)
    if not plan:
        click.echo(f"[ERROR] Plan '{plan_id}' not found.")
        return

    try:
        review_file = prompter.generate_prompts_step_by_step(plan_id)
        if review_file:
            click.echo(f"[OK] Prompts review file ready: {review_file}")
            click.echo(f"[PAUSED] Inspect/refine the prompts, then run: python cli.py approve-prompts {plan_id}")
    except Exception as e:
        click.echo(f"[ERROR] Prompt generation failed: {e}")


@cli.command("approve-prompts")
@click.argument("plan_id")
def approve_prompts_cmd(plan_id):
    """Approval Gate 2: Approve edited prompts and lock them into the database."""
    success = prompter.approve_prompts(plan_id)
    if success:
        click.echo(f"[SUCCESS] Prompts approved for plan '{plan_id}'.")
        click.echo("Ready for Phase 3: Continuous Image Generation.")
    else:
        click.echo(f"[ERROR] Failed to approve prompts for plan '{plan_id}'.")


@cli.command("generate-frames")
@click.argument("plan_id")
@click.option("--force", is_flag=True, default=False, help="Force regenerate existing frames")
def generate_frames_cmd(plan_id, force):
    """Phase 3: Continuous Image Chaining (Img2Img) for all shots."""
    try:
        result = image_chainer.run_image_chaining(plan_id=plan_id, force_regenerate=force)
        click.echo(f"[OK] Rendered {len(result['shots'])} chained frames.")
        click.echo(f"Ready for Phase 4: Video Synthesis (Wan 2.1).")
    except Exception as e:
        click.echo(f"[ERROR] Frame generation failed: {e}")


@cli.command("generate-images")
@click.argument("plan_id")
@click.option("--force", is_flag=True, default=False, help="Force regenerate existing frames")
def generate_images_alias(plan_id, force):
    """Alias for generate-frames."""
    generate_frames_cmd.callback(plan_id, force)


@cli.command("generate-videos")
@click.argument("plan_id")
@click.option("--force", is_flag=True, default=False, help="Force regenerate existing clips")
def generate_videos_cmd(plan_id, force):
    """Phase 4: Video Synthesis (Wan 2.1 FLF2V) on Modal."""
    try:
        result = video_synthesizer.render_all_shots_for_plan(plan_id=plan_id, force_regenerate=force)
        click.echo(f"[OK] Rendered {len(result['clips'])} video clips.")
        click.echo(f"Ready for Phase 5: Audio Beat Matching & Assembly.")
    except Exception as e:
        click.echo(f"[ERROR] Video generation failed: {e}")


@cli.command("generate-clips")
@click.argument("plan_id")
@click.option("--force", is_flag=True, default=False, help="Force regenerate existing clips")
def generate_clips_alias(plan_id, force):
    """Alias for generate-videos."""
    generate_videos_cmd.callback(plan_id, force)


@cli.command("show-plan")
@click.argument("plan_id")
def show_plan_cmd(plan_id):
    """View script and shot details for an ad plan."""
    plan = db.get_ad_plan(plan_id)
    if not plan:
        click.echo(f"[ERROR] Plan '{plan_id}' not found.")
        return

    shots = db.list_shots_for_plan(plan_id)
    click.echo(f"\n=== Ad Plan Details: {plan_id} (Status: {plan.get('status')}) ===")
    click.echo(f"Product: {plan.get('product_id')} | Global Seed: {plan.get('global_image_seed')} | Aspect Ratio: {plan.get('aspect_ratio')} | Shots: {len(shots)}")
    if plan.get("base_environment_prompt"):
        click.echo(f"Base Environment (Frame 0): {plan['base_environment_prompt']}")
    click.echo()

    for s in shots:
        click.echo(f"--- SHOT #{s['shot_number']} [{s['narrative_purpose'].upper()}] (Status: {s.get('status')}) ---")
        click.echo(f"Description: {s['visual_description']}")
        if s.get("target_environment_prompt"):
            click.echo(f"Target Prompt: {s['target_environment_prompt']}")
        if s.get("motion_prompt"):
            click.echo(f"Motion Prompt: {s['motion_prompt']}")
        if s.get("start_frame_path"):
            click.echo(f"Start Frame: {s['start_frame_path']}")
        if s.get("end_frame_path"):
            click.echo(f"End Frame: {s['end_frame_path']}")
        if s.get("raw_clip_path"):
            click.echo(f"Raw Clip: {s['raw_clip_path']}")
        click.echo()


if __name__ == "__main__":
    cli()
