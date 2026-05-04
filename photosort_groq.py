#!/usr/bin/env python3
"""
Genesis PhotoSort Pipeline v1.0 — Groq Edition
Uses Llama 4 Scout vision on Groq's free tier.
Free: 1,000 requests/day, 30 RPM, 30,000 TPM.
"""
import os, sys, json, base64, time, argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from io import BytesIO

try:
    from PIL import Image, ExifTags
    from PIL.ExifTags import TAGS, GPSTAGS
except ImportError:
    sys.exit("pip install Pillow")
try:
    from openai import OpenAI
except ImportError:
    sys.exit("pip install openai")
try:
    import imagehash
except ImportError:
    imagehash = None

GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
MAX_IMAGE_DIMENSION = 1120
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".tiff"}
RATE_LIMIT_DELAY = 2.5
QUALITY_THRESHOLD = 5
MAX_RETRIES = 3

VISION_PROMPT = """Analyze this photo for a website photo organization system.

You are sorting hundreds of photos for a graduation/memorial website.
Photos span from infancy through high school senior year of the primary subject.
Return ONLY valid JSON. No markdown, no backticks, no explanation. Just the JSON object:
{
  "subject_count": 1,
  "primary_subject_age_estimate": "5-7",
  "age_confidence": "high",
  "scene_type": "event",
  "scene_description": "One sentence describing the scene",
  "mood": "happy",
  "setting": "outdoor_night",
  "event_type": "family_outing",
  "quality_score": 8,
  "quality_notes": "One sentence on photo quality",
  "suggested_website_use": ["timeline", "childhood"],
  "notable_details": "Distinctive details in the photo"
}
Rules for fields:
- subject_count: integer
- primary_subject_age_estimate: string like "0-1", "2-4", "5-7", "8-10", "11-13", "14-16", "17-18", "adult"
- age_confidence: "low" or "medium" or "high"
- scene_type: one of portrait, group, landscape, event, sports, school, formal, casual, baby, activity, selfie
- mood: one of happy, serious, playful, emotional, candid, posed, silly, proud
- setting: one of indoor_day, indoor_night, outdoor_day, outdoor_night, studio, unknown
- event_type: one of birthday, graduation, sports, school, family_outing, holiday, daily_life, formal_event, travel, religious, unknown
- quality_score: integer 1-10
- suggested_website_use: array from [hero, timeline, about, gallery, childhood, teen, senior, sports, faith, family]
- notable_details: string"""

VISION_PROMPT_WITH_EXIF = VISION_PROMPT + """
EXIF data available:
- Date: {exif_date}
- GPS: {exif_gps}
- Camera: {exif_camera}
Use this metadata to improve your analysis."""


def extract_exif(filepath):
    result = {"date": None, "gps_lat": None, "gps_lon": None,
              "camera_make": None, "camera_model": None,
              "orientation": None, "has_exif": False}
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
                    gps = {GPSTAGS.get(k, k): v for k, v in value.items()}
                    if "GPSLatitude" in gps:
                        lat = _gps_decimal(gps["GPSLatitude"], gps["GPSLatitudeRef"])
                        lon = _gps_decimal(gps["GPSLongitude"], gps["GPSLongitudeRef"])
                        result["gps_lat"], result["gps_lon"] = lat, lon
                except (KeyError, TypeError, ZeroDivisionError):
                    pass
    except Exception as e:
        result["error"] = str(e)
    return result


def _gps_decimal(coords, ref):
    d, m, s = [float(x) for x in coords]
    dec = d + m/60 + s/3600
    return round(-dec if ref in ("S", "W") else dec, 6)


def encode_image_base64(filepath):
    img = Image.open(filepath)
    try:
        exif = img._getexif()
        if exif:
            ot = next((k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None)
            if ot and ot in exif:
                r = {3: 180, 6: 270, 8: 90}.get(exif[ot])
                if r:
                    img = img.rotate(r, expand=True)
    except:
        pass
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def classify_image(client, filepath, exif):
    data_url = encode_image_base64(filepath)
    if exif.get("date") or exif.get("gps_lat"):
        prompt = VISION_PROMPT_WITH_EXIF.format(
            exif_date=exif.get("date", "N/A"),
            exif_gps=f"{exif.get('gps_lat')},{exif.get('gps_lon')}" if exif.get("gps_lat") else "N/A",
            exif_camera=f"{exif.get('camera_make', '')} {exif.get('camera_model', '')}".strip() or "N/A",
        )
    else:
        prompt = VISION_PROMPT

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}}
                    ]
                }],
                temperature=0.1,
                max_completion_tokens=512,
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
            if not raw.startswith("{"):
                start = raw.find("{")
                if start != -1:
                    raw = raw[start:]
            if not raw.endswith("}"):
                end = raw.rfind("}")
                if end != -1:
                    raw = raw[:end + 1]
            return json.loads(raw)
        except json.JSONDecodeError as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)
                continue
            return {"error": f"JSON parse failed after {MAX_RETRIES} tries: {e}", "raw": raw[:200]}
        except Exception as e:
            err_str = str(e)
            if "rate_limit" in err_str.lower() or "429" in err_str:
                wait = (attempt + 1) * 10
                print(f"\n  Rate limited, waiting {wait}s...", end="", flush=True)
                time.sleep(wait)
                continue
            if attempt < MAX_RETRIES - 1:
                time.sleep(3)
                continue
            return {"error": str(e)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genesis PhotoSort — Groq Edition")
    parser.add_argument("input_dir", nargs="?", help="Photo directory")
    parser.add_argument("--job-id", default="test-job")
    parser.add_argument("--api-key", help="Groq API key (or GROQ_API_KEY env)")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--single", help="Test single image")
    args = parser.parse_args()

    if args.single:
        client = OpenAI(
            api_key=args.api_key or os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        exif = extract_exif(args.single)
        print(f"EXIF: {json.dumps(exif, indent=2)}")
        result = classify_image(client, args.single, exif)
        print(f"\nVision: {json.dumps(result, indent=2)}")
    else:
        print("Full pipeline mode — provide input_dir argument")
