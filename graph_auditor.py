#!/usr/bin/env python3
"""Vic Chase Auto-Audit — Cron-ready graph auditor.
Pulls unaudited Neo4j entries, classifies via o3, auto-acts on results.

Actions by classification:
  KEEP     → mark as audited, leave in graph
  SKELETON → auto-delete (null/empty content)
  EMPTY    → auto-delete
  DUPLICATE → log for review, mark audited
  STALE    → log for review, mark audited
  WRONG    → log for review, mark audited

Runs as cron every 30 min. Self-throttles: skips if <10 unaudited entries remain.
"""

import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime

# Config
BATCH_SIZE = 25
OPENAI_KEY_FILE = os.path.expanduser("~/.openai_api_key")
AUDITED_FILE = os.path.expanduser("~/vic-auto-audit/audited-ids.json")
LOG_DIR = os.path.expanduser("~/vic-auto-audit/logs")
REVIEW_DIR = os.path.expanduser("~/vic-auto-audit/review")
BRAIN_FILE = os.path.expanduser("~/vic-auto-audit/vic-auditor-brain.md")
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "GenesisGraph2026"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
MODEL = "o3-mini"  # cheaper than o3 for classification work

# Ensure directories
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(REVIEW_DIR, exist_ok=True)

def load_key():
    with open(OPENAI_KEY_FILE) as f:
        return f.read().strip()

def load_audited():
    if os.path.exists(AUDITED_FILE):
        with open(AUDITED_FILE) as f:
            return set(json.load(f))
    return set()

def save_audited(ids):
    with open(AUDITED_FILE, "w") as f:
        json.dump(sorted(ids), f)

def cypher(query):
    result = subprocess.run(
        ["cypher-shell", "-a", NEO4J_URI, "-u", NEO4J_USER, "-p", NEO4J_PASS,
         "--format", "plain", query],
        capture_output=True, text=True, timeout=30
    )
    return result.stdout.strip()

def get_unaudited_entries(audited_ids, batch_size):
    """Get entries not yet audited."""
    # Get all JARVIS entries (the biggest backlog)
    raw = cypher(f'''
    MATCH (n) WHERE n.agent IN ["jarvis", "JARVIS"]
    WITH n, id(n) as nid ORDER BY nid
    RETURN nid, labels(n)[0] as label,
      coalesce(n.content, n.description, n.text, n.result_preview, n.detail, "") as content,
      coalesce(n.timestamp, "") as timestamp,
      coalesce(n.status, "") as status,
      coalesce(n.category, "") as category
    LIMIT 500
    ''')

    if not raw:
        return []

    entries = []
    for line in raw.split("\n"):
        if not line.strip() or line.startswith("nid"):
            continue
        parts = line.split(", ", 5)
        if len(parts) < 2:
            continue
        try:
            nid = int(parts[0].strip())
        except ValueError:
            continue
        if str(nid) in audited_ids:
            continue
        entries.append({
            "neo4j_id": nid,
            "label": parts[1].strip() if len(parts) > 1 else "",
            "content": parts[2].strip('" ') if len(parts) > 2 else "",
            "timestamp": parts[3].strip('" ') if len(parts) > 3 else "",
            "status": parts[4].strip('" ') if len(parts) > 4 else "",
            "category": parts[5].strip('" ') if len(parts) > 5 else "",
        })
        if len(entries) >= batch_size:
            break

    return entries

def classify_batch(entries, api_key):
    """Send entries to o3-mini for classification."""
    entries_text = ""
    for e in entries:
        content_preview = e["content"][:200] if e["content"] else "(empty)"
        entries_text += f"ID:{e['neo4j_id']} | Label:{e['label']} | Content:{content_preview}\n"

    prompt = f"""Classify each Neo4j entry below. These are from the JARVIS agent in the Genesis Legacy AI fleet.

CLASSIFICATION RULES:
- KEEP: Real, useful data (decisions, facts, project context, technical info)
- SKELETON: No content, null fields, placeholder only
- EMPTY: Has structure but no meaningful content
- DUPLICATE: Same claim as another entry (note which one)
- STALE: Outdated info that's been superseded
- WRONG: Factually incorrect or fabricated

ENTRIES:
{entries_text}

Return ONLY a JSON array. Each element: {{"neo4j_id": <int>, "classification": "<str>", "reason": "<str>"}}
No markdown, no commentary."""

    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are Vic Chase, an independent graph auditor. You classify knowledge graph entries with precision. When in doubt, classify as KEEP — false deletes are worse than keeping marginal data."},
            {"role": "user", "content": prompt}
        ],
    }).encode()

    req = urllib.request.Request(
        OPENAI_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode())
        content = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})
        return content, usage

def parse_classifications(raw):
    """Parse JSON from o3 response."""
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1]
        clean = clean.rsplit("```", 1)[0]
    return json.loads(clean)

def delete_entry(neo4j_id):
    """Delete a single Neo4j node."""
    cypher(f"MATCH (n) WHERE id(n) = {neo4j_id} DETACH DELETE n")

def main():
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = os.path.join(LOG_DIR, f"audit-{timestamp}.log")

    def log(msg):
        line = f"[{datetime.now().isoformat()}] {msg}"
        print(line)
        with open(log_file, "a") as f:
            f.write(line + "\n")

    log("=== Vic Auto-Audit Starting ===")

    api_key = load_key()
    audited = load_audited()
    log(f"Previously audited: {len(audited)} entries")

    entries = get_unaudited_entries(audited, BATCH_SIZE)
    if len(entries) < 5:
        log(f"Only {len(entries)} unaudited entries remain. Skipping this run.")
        return

    log(f"Processing {len(entries)} unaudited entries")

    try:
        raw_result, usage = classify_batch(entries, api_key)
        log(f"o3-mini tokens — input: {usage.get('prompt_tokens', '?')}, output: {usage.get('completion_tokens', '?')}")
    except Exception as e:
        log(f"ERROR calling o3-mini: {e}")
        return

    try:
        classifications = parse_classifications(raw_result)
    except json.JSONDecodeError as e:
        log(f"ERROR parsing o3-mini response: {e}")
        log(f"Raw response: {raw_result[:500]}")
        return

    # Process results
    stats = {"KEEP": 0, "SKELETON": 0, "EMPTY": 0, "DUPLICATE": 0, "STALE": 0, "WRONG": 0, "unknown": 0}
    auto_deleted = 0
    flagged_for_review = []

    for c in classifications:
        nid = c.get("neo4j_id")
        cls = c.get("classification", "unknown").upper()
        reason = c.get("reason", "")

        stats[cls] = stats.get(cls, 0) + 1

        if cls in ("SKELETON", "EMPTY"):
            delete_entry(nid)
            auto_deleted += 1
            log(f"  DELETED {nid}: {cls} — {reason}")
        elif cls in ("DUPLICATE", "STALE", "WRONG"):
            flagged_for_review.append(c)
            log(f"  FLAGGED {nid}: {cls} — {reason}")
        else:
            log(f"  KEEP {nid}: {reason[:80]}")

        audited.add(str(nid))

    save_audited(audited)

    # Write review file if there are flagged entries
    if flagged_for_review:
        review_file = os.path.join(REVIEW_DIR, f"review-{timestamp}.json")
        with open(review_file, "w") as f:
            json.dump(flagged_for_review, f, indent=2)
        log(f"Flagged {len(flagged_for_review)} entries for review → {review_file}")

    log(f"\n=== SUMMARY ===")
    log(f"Processed: {len(classifications)}")
    for cls, count in sorted(stats.items()):
        if count > 0:
            log(f"  {cls}: {count}")
    log(f"Auto-deleted: {auto_deleted}")
    log(f"Flagged for review: {len(flagged_for_review)}")
    log(f"Total audited (cumulative): {len(audited)}")
    log(f"=== Done ===")

if __name__ == "__main__":
    main()
