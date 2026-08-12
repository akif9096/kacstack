"""
pipeline.py
-----------
Runs the full L1 assignment pipeline end-to-end:
  1. Load messages.csv in chronological order.
  2. Part 1: classify every message.
  3. Part 2: extract tasks/events for classified action_required /
     meeting_or_event messages.
  4. Part 3: detect + mask sensitive information.
  5. Write JSON output files to output/.

Usage:
    python src/pipeline.py --data data/messages.csv --outdir output
"""
import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from classify import classify_message
from extract import extract_item
from sensitive import detect_sensitive, mask_message


def load_messages(path: str):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # Ensure chronological order (dataset is already sorted, but don't assume).
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def run(data_path: str, outdir: str):
    rows = load_messages(data_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    classifications = []
    extracted_items = []
    sensitive_findings = []
    category_counts = {}

    for row in rows:
        mid = row["message_id"]
        sender = row["sender"]
        text = row["message"]
        try:
            ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
        except Exception:
            ts = None

        # Part 1
        c = classify_message(mid, sender, text)
        classifications.append(asdict(c))
        category_counts[c.category] = category_counts.get(c.category, 0) + 1

        # Part 2
        item = extract_item(mid, c.category, text, msg_ts=ts)
        if item is not None:
            extracted_items.append(asdict(item))

        # Part 3
        finding = detect_sensitive(mid, text)
        if finding is not None:
            sensitive_findings.append(asdict(finding))

    with open(outdir / "classifications.json", "w") as f:
        json.dump(classifications, f, indent=2)

    with open(outdir / "tasks_events.json", "w") as f:
        json.dump(extracted_items, f, indent=2)

    with open(outdir / "sensitive_report.json", "w") as f:
        json.dump(sensitive_findings, f, indent=2)

    summary = {
        "total_messages": len(rows),
        "category_counts": category_counts,
        "tasks_and_events_extracted": len(extracted_items),
        "sensitive_messages_detected": len(sensitive_findings),
    }
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return classifications, extracted_items, sensitive_findings, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/messages.csv")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    run(args.data, args.outdir)
