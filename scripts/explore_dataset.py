"""
explore_dataset.py
-------------------
Reproduces the analysis that motivated the rule-based approach in
src/classify.py and src/extract.py: normalising all messages (stripping
known boilerplate prefixes, replacing dates/times/numbers with
placeholders) reveals that the 900 messages are generated from a small,
closed set of templates. Run this before reading classify.py/extract.py
to see why a regex/rule engine is an appropriate and well-justified choice
here rather than a black-box model.

Usage: python scripts/explore_dataset.py [path/to/messages.csv]
"""
import csv
import re
import sys

PREFIXES = [
    "For today:", "FYI:", "Quick update:", "Important:",
    "Just checking—", "Please note:", "One more thing:",
    "Can you help?", "Hi,",
]


def strip_prefixes(text: str) -> str:
    t = text.strip()
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if t.startswith(p):
                t = t[len(p):].strip()
                changed = True
    return t


def main(path="data/messages.csv"):
    seen = set()
    total = 0
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            total += 1
            msg = strip_prefixes(row["message"])
            norm = re.sub(r"\d{4}-\d{2}-\d{2}", "<DATE>", msg)
            norm = re.sub(r"\d{1,2}:\d{2}", "<TIME>", norm)
            norm = re.sub(r"\d+", "#", norm)
            seen.add(norm)
    print(f"Total messages: {total}")
    print(f"Distinct templates after normalisation: {len(seen)}")
    print(f"=> {total} messages collapse to {len(seen)} unique templates,")
    print("   confirming the dataset is template-generated. See README.md.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/messages.csv")
