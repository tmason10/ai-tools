#!/usr/bin/env python3
"""
Genesis PhotoSort Pipeline v1.0
Automated photo organization for website builds.
Runs on Mac Mini M4 Pro — uses Claude Sonnet Vision API for classification.
"""
import os
import sys
import json
import base64
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

try:
    from PIL import Image, ExifTags
    from PIL.ExifTags import TAGS, GPSTAGS
except ImportError:
    sys.exit("Missing Pillow: pip install Pillow")

try:
    import imagehash
except ImportError:
    imagehash = None

try:
    import anthropic
except ImportError:
    sys.exit("Missing anthropic SDK: pip install anthropic")

# ── Config ──────────────────────────────────────────────────────────────
VISION_MODEL = "claude-sonnet-4-20250514"
MAX_IMAGE_DIMENSION = 1568
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".tiff"}
RATE_LIMIT_DELAY = 1.0
QUALITY_THRESHOLD = 5

VISION_PROMPT = """Analyze this photo for a website photo organization system.
You are helping sort hundreds of photos for a graduation/memorial website.
The photos span from infancy through high school senior year.
Return ONLY valid JSON (no markdown, no backticks) with these exact fields:
{
  "subject_count": <int>,
  "primary_subject_age_estimate": "<string like '5-7', '14-16', 'baby', 'infant', 'adult'>",
  "age_confidence": "<low|medium|high>",
  "scene_type": "<portrait|group|landscape|event|sports|school|formal|casual|baby|activity|selfie>",
  "scene_description": "<1 sentence>",
  "mood": "<happy|serious|playful|emotional|candid|posed|silly|proud>",
  "setting": "<indoor_day|indoor_night|outdoor_day|outdoor_night|studio|unknown>",
  "event_type": "<birthday|graduation|sports|school|family_outing|holiday|daily_life|formal_event|travel|religious|unknown>",
  "quality_score": <1-10>,
  "quality_notes": "<1 sentence on focus, lighting, composition>",
  "suggested_website_use": ["<from: hero, timeline, about, gallery, childhood, teen, senior, sports, faith, family>"],
  "notable_details": "<anything distinctive — clothing, location clues, expressions, props>"
}

IMPORTANT: Be specific about age estimates. Look at face shape, body proportions, teeth, height relative to surroundings."""

VISION_PROMPT_WITH_EXIF = VISION_PROMPT + """

EXIF metadata for this image:
- Date taken: {exif_date}
- GPS coordinates: {exif_gps}
- Camera: {exif_camera}
Use this to improve your analysis. The date helps confirm age estimates."""


# ── Stage 1: EXIF Extraction ───────────────────────────────────────────
def extract_exif(filepath: str) -> dict:
    """Extract EXIF metadata from an image file."""
    result = {
        "date": None, "gps_lat": None, "gps_lon": None,
        "camera_make": None, "camera_model": None,
        "orientation": None, "has_exif": False,
    }
    try:
        img = Image.open(filepath)
        exif_data = img._getexif()
        if not exif_data:
            return result
        result["has_exif"] = True
        for tag_id, value in exif_data.items():
            tag = TAGS.get(tag_id, str(tag_id))
            if tag == "DateTimeOriginal" or (tag == "DateTime" and not result["date"]):
                result["date"] = str(value)
            elif tag == "Make":
                result["camera_make"] = str(value).strip()
            elif tag == "Model":
                result["camera_model"] = str(value).strip()
            elif tag == "Orientation":
                result["orientation"] = value
            elif tag == "GPSInfo":
                try:
                    gps = {}
                    for k, v in value.items():
                        gps[GPSTAGS.get(k, k)] = v
                    if "GPSLatitude" in gps and "GPSLatitudeRef" in gps:
                        lat = _gps_to_decimal(gps["GPSLatitude"], gps["GPSLatitudeRef"])
                        lon = _gps_to_decimal(gps["GPSLongitude"], gps["GPSLongitudeRef"])
                        result["gps_lat"] = lat
                        result["gps_lon"] = lon
                except (KeyError, TypeError, ZeroDivisionError):
                    pass
    except Exception as e:
        result["error"] = str(e)
    return result


def _gps_to_decimal(coords, ref):
    """Convert GPS coordinates to decimal degrees."""
    d, m, s = [float(x) for x in coords]
    decimal = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        decimal = -decimal
    return round(decimal, 6)


# ── Stage 2: Vision Classification ─────────────────────────────────────
def encode_image(filepath: str) -> tuple:
    """Resize and base64-encode an image for the API."""
    img = Image.open(filepath)
    # Auto-rotate based on EXIF
    try:
        exif = img._getexif()
        if exif:
            orientation_tag = next(
                (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None
            )
            if orientation_tag and orientation_tag in exif:
                orientation = exif[orientation_tag]
                rotations = {3: 180, 6: 270, 8: 90}
                if orientation in rotations:
                    img = img.rotate(rotations[orientation], expand=True)
    except (AttributeError, KeyError, TypeError):
        pass
    # Convert HEIC/TIFF to JPEG
    if filepath.lower().endswith((".heic", ".tiff")):
        img = img.convert("RGB")
    # Resize if needed
    w, h = img.size
    if max(w, h) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    # Encode
    from io import BytesIO
    buf = BytesIO()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return b64, "image/jpeg"


def classify_image(client, filepath: str, exif: dict) -> dict:
    """Send a single image to Claude Sonnet Vision for classification."""
    b64, media_type = encode_image(filepath)
    if exif.get("date") or exif.get("gps_lat"):
        prompt = VISION_PROMPT_WITH_EXIF.format(
            exif_date=exif.get("date", "Not available"),
            exif_gps=f"{exif.get('gps_lat')}, {exif.get('gps_lon')}" if exif.get("gps_lat") else "Not available",
            exif_camera=f"{exif.get('camera_make', '')} {exif.get('camera_model', '')}".strip() or "Not available",
        )
    else:
        prompt = VISION_PROMPT
    try:
        response = client.messages.create(
            model=VISION_MODEL,
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        return json.loads(raw.strip())
    except json.JSONDecodeError as e:
        return {"error": f"JSON parse failed: {e}", "raw_response": raw}
    except Exception as e:
        return {"error": str(e)}


# ── Stage 3: Clustering ────────────────────────────────────────────────
AGE_BUCKETS = {
    "infant_0-1": (0, 1),
    "toddler_2-4": (2, 4),
    "child_5-8": (5, 8),
    "tween_9-12": (9, 12),
    "teen_13-15": (13, 15),
    "senior_16-18": (16, 18),
    "adult": (19, 999),
    "unknown": None,
}


def age_string_to_midpoint(age_str: str):
    """Convert age estimate string to a numeric midpoint."""
    age_str = age_str.lower().strip()
    if age_str in ("baby", "infant", "newborn"):
        return 0.5
    if age_str in ("toddler",):
        return 3
    if age_str in ("adult",):
        return 25
    if "-" in age_str:
        try:
            parts = age_str.split("-")
            return (float(parts[0]) + float(parts[1])) / 2
        except (ValueError, IndexError):
            pass
    try:
        return float(age_str)
    except ValueError:
        return None


def assign_age_bucket(age_estimate: str) -> str:
    """Assign a photo to an age bucket based on the vision estimate."""
    midpoint = age_string_to_midpoint(age_estimate)
    if midpoint is None:
        return "unknown"
    for bucket_name, bounds in AGE_BUCKETS.items():
        if bounds is None:
            continue
        if bounds[0] <= midpoint <= bounds[1]:
            return bucket_name
    return "unknown"


def detect_duplicates(photos: list) -> list:
    """Find near-duplicate photos using perceptual hashing."""
    if imagehash is None:
        return []
    hashes = {}
    duplicates = []
    for photo in photos:
        try:
            img = Image.open(photo["filepath"])
            h = imagehash.phash(img)
            for existing_file, existing_hash in hashes.items():
                if abs(h - existing_hash) < 8:
                    duplicates.append((existing_file, photo["filepath"]))
            hashes[photo["filepath"]] = h
        except Exception:
            pass
    return duplicates


def cluster_photos(photos: list) -> dict:
    """Group photos into categories."""
    categories = defaultdict(lambda: defaultdict(list))
    for photo in photos:
        vision = photo.get("vision", {})
        if "error" in vision:
            categories["error"]["unprocessed"].append(photo)
            continue
        age_est = vision.get("primary_subject_age_estimate", "unknown")
        bucket = assign_age_bucket(age_est)
        event = vision.get("event_type", "uncategorized")
        categories[bucket][event].append(photo)
    return dict(categories)


# ── Stage 4: Manifest Generation ───────────────────────────────────────
def generate_manifest(job_id: str, photos: list, categories: dict, duplicates: list) -> dict:
    """Generate the final manifest for build agents."""
    def top_picks(photo_list, n=3):
        scored = [p for p in photo_list if p.get("vision", {}).get("quality_score", 0) >= QUALITY_THRESHOLD]
        scored.sort(key=lambda x: x.get("vision", {}).get("quality_score", 0), reverse=True)
        return [p["filename"] for p in scored[:n]]

    hero_candidates = [p for p in photos if "hero" in p.get("vision", {}).get("suggested_website_use", [])]
    hero_candidates.sort(key=lambda x: x.get("vision", {}).get("quality_score", 0), reverse=True)

    timeline_map = {}
    for bucket_name, events in categories.items():
        if bucket_name in ("error", "unknown"):
            continue
        all_in_bucket = []
        for event_photos in events.values():
            all_in_bucket.extend(event_photos)
        timeline_map[bucket_name] = top_picks(all_in_bucket, n=5)

    flagged = [p["filename"] for p in photos
               if p.get("vision", {}).get("quality_score", 0) < QUALITY_THRESHOLD
               and "error" not in p.get("vision", {})]

    cat_summary = {}
    for bucket_name, events in categories.items():
        total = sum(len(v) for v in events.values())
        all_in = []
        for plist in events.values():
            all_in.extend(plist)
        cat_summary[bucket_name] = {
            "count": total,
            "top_picks": top_picks(all_in),
            "subcategories": {evt: [p["filename"] for p in plist] for evt, plist in events.items()},
        }

    manifest = {
        "job_id": job_id,
        "generated_at": datetime.now().isoformat(),
        "total_photos": len(photos),
        "processed": len([p for p in photos if "error" not in p.get("vision", {})]),
        "flagged_for_review": len(flagged),
        "duplicates_found": len(duplicates),
        "categories": cat_summary,
        "website_mapping": {
            "hero": [p["filename"] for p in hero_candidates[:5]],
            "timeline": timeline_map,
            "gallery": [p["filename"] for p in photos if p.get("vision", {}).get("quality_score", 0) >= 7][:20],
        },
        "flagged_photos": flagged,
        "photos": [{
            "filename": p["filename"],
            "filepath": p["filepath"],
            "exif": p.get("exif", {}),
            "vision": p.get("vision", {}),
            "age_bucket": assign_age_bucket(p.get("vision", {}).get("primary_subject_age_estimate", "unknown")),
        } for p in photos],
    }
    return manifest


# ── Main Pipeline ──────────────────────────────────────────────────────
def scan_directory(input_dir: str) -> list:
    """Find all supported image files in directory."""
    files = []
    input_path = Path(input_dir)
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(input_path.rglob(f"*{ext}"))
        files.extend(input_path.rglob(f"*{ext.upper()}"))
    seen = set()
    unique = []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            unique.append(str(f))
    return sorted(unique)


def run_pipeline(input_dir: str, job_id: str, api_key: str = None, output_dir: str = None):
    """Run the full PhotoSort pipeline."""
    print(f"\n{'='*60}")
    print(f"  Genesis PhotoSort Pipeline v1.0")
    print(f"  Job: {job_id}")
    print(f"{'='*60}\n")

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    if output_dir is None:
        output_dir = os.path.join(input_dir, ".photosort")
    os.makedirs(output_dir, exist_ok=True)

    # Stage 1: Scan & EXIF
    print("[Stage 1] Scanning directory and extracting EXIF...")
    image_files = scan_directory(input_dir)
    print(f"  Found {len(image_files)} images")

    photos = []
    exif_count = 0
    for filepath in image_files:
        exif = extract_exif(filepath)
        if exif["has_exif"] and exif["date"]:
            exif_count += 1
        photo = {"filename": os.path.basename(filepath), "filepath": filepath, "exif": exif}
        if imagehash:
            try:
                img = Image.open(filepath)
                photo["phash"] = str(imagehash.phash(img))
            except Exception:
                photo["phash"] = None
        photos.append(photo)

    print(f"  EXIF with dates: {exif_count}/{len(photos)} ({exif_count/max(len(photos),1)*100:.0f}%)")

    # Stage 2: Vision Classification
    print(f"\n[Stage 2] Classifying with Claude Sonnet Vision...")
    print(f"  Estimated cost: ${len(photos) * 0.004:.2f}")
    print(f"  Estimated time: {len(photos) * 2:.0f} seconds\n")

    for i, photo in enumerate(photos):
        print(f"  [{i+1}/{len(photos)}] {photo['filename']}...", end=" ", flush=True)
        vision_result = classify_image(client, photo["filepath"], photo["exif"])
        photo["vision"] = vision_result
        if "error" in vision_result:
            print(f"ERROR: {vision_result['error'][:60]}")
        else:
            age = vision_result.get("primary_subject_age_estimate", "?")
            scene = vision_result.get("scene_type", "?")
            quality = vision_result.get("quality_score", "?")
            print(f"age={age}, scene={scene}, quality={quality}")
        # Save progress
        with open(os.path.join(output_dir, "progress.json"), "w") as f:
            json.dump({"processed": i + 1, "total": len(photos)}, f)
        time.sleep(RATE_LIMIT_DELAY)

    # Stage 3: Clustering
    print(f"\n[Stage 3] Clustering photos...")
    categories = cluster_photos(photos)
    duplicates = detect_duplicates(photos) if imagehash else []
    for bucket, events in categories.items():
        total = sum(len(v) for v in events.values())
        print(f"  {bucket}: {total} photos")
    if duplicates:
        print(f"  Duplicates found: {len(duplicates)} pairs")

    # Stage 4: Manifest
    print(f"\n[Stage 4] Generating manifest...")
    manifest = generate_manifest(job_id, photos, categories, duplicates)
    manifest_path = os.path.join(output_dir, "photosort_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"  Manifest saved: {manifest_path}")

    print(f"\n{'='*60}")
    print(f"  COMPLETE: {manifest['processed']}/{manifest['total_photos']} classified")
    print(f"  Categories: {len([k for k in categories if k not in ('error','unknown')])}")
    print(f"  Flagged for review: {manifest['flagged_for_review']}")
    print(f"  Hero candidates: {len(manifest['website_mapping']['hero'])}")
    print(f"{'='*60}\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genesis PhotoSort Pipeline")
    parser.add_argument("input_dir", help="Directory containing photos")
    parser.add_argument("--job-id", default="test-job", help="Job identifier")
    parser.add_argument("--api-key", help="Anthropic API key (or set ANTHROPIC_API_KEY)")
    parser.add_argument("--output-dir", help="Output directory for manifest")
    parser.add_argument("--single", help="Process a single image (for testing)")
    args = parser.parse_args()

    if args.single:
        client = anthropic.Anthropic(api_key=args.api_key) if args.api_key else anthropic.Anthropic()
        exif = extract_exif(args.single)
        print(f"EXIF: {json.dumps(exif, indent=2)}")
        result = classify_image(client, args.single, exif)
        print(f"\nVision: {json.dumps(result, indent=2)}")
    else:
        run_pipeline(args.input_dir, args.job_id, args.api_key, args.output_dir)
