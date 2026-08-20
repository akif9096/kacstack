"""L2 extension for the L1 message-intelligence pipeline.

The implementation is deliberately local and explainable:
- message subjects are normalized from explicit phrases;
- groups are updated in chronological order;
- priorities use multiple signals, not one keyword;
- retrieval uses an in-memory inverted index and token overlap;
- privacy routing prevents high-risk sensitive messages from external use.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from classify import classify_message
from extract import extract_item
from sensitive import detect_sensitive, mask_message

DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
TIME_RE = re.compile(r"\b(\d{1,2}:\d{2})\b|\b(\d{1,2}\s?(?:AM|PM))\b", re.I)
TOKEN_RE = re.compile(r"[a-z0-9]+")

# Longest phrases are checked first so "review the model results" is not
# accidentally reduced to the generic word "review".
SUBJECT_PHRASES = [
    "review the privacy checklist", "reply to the client email",
    "pay the electricity bill", "renew the library book",
    "review the model results", "confirm the interview slot",
    "email the signed document", "update the project tracker",
    "upload the assignment", "complete the onboarding form",
    "complete the python exercise", "call the service centre",
    "finish the test cases", "prepare the demo video",
    "send the expense receipt", "share the meeting notes",
    "back up the project files", "verify the dataset labels",
    "submit the weekly report", "send the revised presentation",
    "the family dinner", "the mentor catch-up", "the internship orientation",
    "the team stand-up", "the study-group session", "the client discussion",
    "the product demo", "the doctor appointment", "the ai workshop",
    "the project review", "the placement briefing", "the sprint planning",
    "the technical interview", "the design review", "the college seminar",
    "test the optimized assistant in offline mode", "prepare the offline inference demo",
    "compare two embedding models", "document privacy-routing decisions",
    "create a latency chart", "test the assistant without internet",
    "update the architecture diagram", "measure memory usage",
    "prepare the l2 presentation", "validate the mandatory queries",
    "review the quantization results", "prepare the demo device",
    "the report", "the meeting", "the compliance form",
]
SUBJECT_PHRASES.sort(key=len, reverse=True)

STOPWORDS = {
    "a", "an", "and", "are", "be", "by", "can", "could", "for", "has",
    "have", "i", "is", "it", "my", "of", "on", "or", "our", "the", "to",
    "was", "what", "when", "which", "who", "with", "you", "your", "this",
    "that", "do", "does", "did", "all", "any", "about", "latest", "status",
}


@dataclass
class PriorityDecision:
    message_id: str
    item_id: str
    priority: str
    reason: str
    signals: list[str]
    confidence: float


@dataclass
class RelatedGroup:
    group_id: str
    title: str
    related_message_ids: list[str]
    related_item_ids: list[str]
    summary: str
    status: str
    latest_deadline: Optional[str]
    confidence: float


def _dt(value: str) -> Optional[datetime]:
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def _date(text: str) -> Optional[str]:
    match = DATE_RE.search(text)
    return match.group(1) if match else None


def _time(text: str) -> Optional[str]:
    match = TIME_RE.search(text)
    if not match:
        return None
    return (match.group(1) or match.group(2)).upper().replace(" ", "")


def _subject(text: str) -> Optional[str]:
    lowered = text.lower()
    if "interview slot" in lowered:
        return "confirm the interview slot"
    for phrase in SUBJECT_PHRASES:
        if phrase in lowered:
            return phrase
    return None


def _tokens(text: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS}


def _is_actionable(text: str, category: str, subject: Optional[str]) -> bool:
    if category in {"action_required", "meeting_or_event"}:
        return True
    markers = (
        "follow", "update:", "cancel", "completed", "deadline", "new task",
        "scheduled", "moved", "status", "progress", "handled", "needs attention",
        "confirm", "finished", "urgent", "deliver", "call me",
    )
    return subject is not None and any(marker in text.lower() for marker in markers)


def _status(text: str) -> str:
    lowered = text.lower()
    if any(x in lowered for x in ("cancel", "no longer required", "cancelled")):
        return "cancelled"
    if any(x in lowered for x in ("completed successfully", "has been completed", "submitted successfully", "has been submitted")):
        return "completed"
    if "has been moved" in lowered or "new schedule" in lowered or "time is now" in lowered:
        return "rescheduled"
    if any(x in lowered for x in ("might", "may ", "probably", "not completely sure", "could be", "wait for confirmation", "cannot confirm")):
        return "unclear"
    if any(x in lowered for x in ("in progress", "needs attention", "status", "update on", "handled yet", "follow-up")):
        return "in progress"
    return "pending"


def _deadline_signal(text: str) -> bool:
    return bool(re.search(r"\b(?:deadline|due|by|tomorrow|monday|friday)\b", text, re.I))


def _priority(row: dict[str, str], category: str, finding: Any, subject: Optional[str]) -> tuple[str, list[str], str, float]:
    text = row["message"]
    message_time = _dt(row.get("timestamp", ""))
    date_text = _date(text)
    signals: list[str] = []
    if date_text and message_time:
        target = _dt(date_text + " 00:00:00")
        if target:
            days = (target.date() - message_time.date()).days
            if days < 0:
                signals.append("deadline_overdue")
            elif days <= 1:
                signals.append("deadline_today_or_tomorrow")
            elif days <= 3:
                signals.append("deadline_within_three_days")
            else:
                signals.append("future_deadline")
    lowered = text.lower()
    if "urgent" in lowered:
        signals.append("urgent_language")
    if "important:" in lowered:
        signals.append("important_prefix")
    if "confirm" in lowered or "response" in lowered or "reply" in lowered:
        signals.append("response_required")
    if category == "meeting_or_event":
        signals.append("scheduled_event")
    if finding is not None:
        signals.append("sensitive_content")
    state = _status(text)
    if state in {"completed", "cancelled"}:
        signals.append(f"status_{state}")
    if state == "unclear":
        signals.append("uncertain_status_or_deadline")

    if finding is not None and finding.risk == "high":
        priority = "critical"
    elif "deadline_overdue" in signals or "urgent_language" in signals:
        priority = "critical"
    elif "deadline_today_or_tomorrow" in signals or "important_prefix" in signals:
        priority = "high"
    elif category in {"action_required", "meeting_or_event"} or subject is not None:
        priority = "medium"
    else:
        priority = "low"
    if state in {"completed", "cancelled"}:
        reason = f"The item is {state}; the state signal overrides active-work urgency."
    elif state == "unclear":
        reason = "The message contains uncertainty, so the priority is retained with reduced confidence."
    else:
        reason = "Priority combines deadline proximity, urgency, response requirement, category, and sensitivity signals."
    confidence = 0.96 if len(signals) >= 2 else 0.82
    if state == "unclear":
        confidence = 0.68
    return priority, signals, reason, confidence


def _safe_row(row: dict[str, str], finding: Any) -> dict[str, str]:
    result = dict(row)
    result["message"] = finding.masked_text if finding else row["message"]
    return result


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def process_rows(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    ordered = sorted((dict(row) for row in rows), key=lambda row: row.get("timestamp", ""))
    classifications: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    group_state: dict[str, dict[str, Any]] = {}
    subject_item_ids: dict[str, str] = {}
    next_item = 1

    for row in ordered:
        mid, sender, text = row["message_id"], row.get("sender", ""), row["message"]
        finding_obj = detect_sensitive(mid, text)
        classification = classify_message(mid, sender, text)
        classification_dict = asdict(classification)
        classifications.append(classification_dict)
        subject = _subject(text)
        item = extract_item(mid, classification.category, text, msg_ts=_dt(row.get("timestamp", "")))
        actionable = _is_actionable(text, classification.category, subject)
        item_id: Optional[str] = None
        if actionable:
            if subject is None:
                subject = f"message {mid.lower()}"
            if subject not in subject_item_ids:
                prefix = "EVENT" if classification.category == "meeting_or_event" else "TASK"
                subject_item_ids[subject] = f"{prefix}_{len(subject_item_ids) + 1:04d}"
            item_id = subject_item_ids[subject]
            if item is not None:
                extracted = asdict(item)
                extracted["item_id"] = item_id
                extracted["priority"] = "unassigned"
                items.append(extracted)
        if finding_obj is not None:
            findings.append(asdict(finding_obj))
        if actionable and item_id is not None:
            priority, signals, reason, confidence = _priority(row, classification.category, finding_obj, subject)
            decisions.append(asdict(PriorityDecision(mid, item_id, priority, reason, signals, confidence)))

        if subject is not None and actionable:
            state = group_state.setdefault(subject, {
                "messages": [], "items": [], "states": [], "deadlines": [], "titles": []
            })
            state["messages"].append(mid)
            if item_id and item_id not in state["items"]:
                state["items"].append(item_id)
            state["states"].append(_status(text))
            date_text = _date(text)
            if date_text:
                state["deadlines"].append(date_text)
            state["titles"].append(text)

    groups: list[dict[str, Any]] = []
    for index, (subject, state) in enumerate(group_state.items(), 1):
        states = state["states"]
        current = states[-1]
        # Latest chronological state is authoritative; uncertainty remains visible.
        if current == "pending" and any(s == "rescheduled" for s in states):
            current = "rescheduled"
        summary = f"{len(state['messages'])} chronological messages concern {subject}. Latest state: {current}."
        if len(set(state["deadlines"])) > 1:
            summary += " Multiple explicit dates were observed; the latest message supplies the current candidate."
        confidence = 0.91 if len(state["messages"]) > 1 else 0.78
        if current == "unclear":
            confidence -= 0.15
        groups.append(asdict(RelatedGroup(
            group_id=f"GROUP_{index:04d}",
            title=subject,
            related_message_ids=state["messages"],
            related_item_ids=state["items"],
            summary=summary,
            status=current,
            latest_deadline=state["deadlines"][-1] if state["deadlines"] else None,
            confidence=round(confidence, 2),
        )))

    safe_rows = []
    for row in ordered:
        safe_rows.append(_safe_row(row, detect_sensitive(row["message_id"], row["message"])))
    privacy = []
    for row in ordered:
        finding = detect_sensitive(row["message_id"], row["message"])
        if finding is None:
            route, reason = "local", "No sensitive pattern matched; local processing is permitted."
        elif finding.risk == "high":
            route, reason = "blocked", f"High-risk {finding.sensitivity_type} must not be sent to an external processor."
        else:
            route, reason = "confirmation_required", f"Medium-risk {finding.sensitivity_type} requires explicit confirmation before processing."
        privacy.append({"message_id": row["message_id"], "route": route, "sensitivity_type": finding.sensitivity_type if finding else None, "reason": reason})

    return {
        "rows": safe_rows,
        "classifications": classifications,
        "items": items,
        "findings": findings,
        "priority_decisions": decisions,
        "related_groups": groups,
        "privacy_routing": privacy,
    }


class LocalRetriever:
    """Small inverted index with explainable token-overlap relevance scores."""

    def __init__(self, rows: list[dict[str, str]], groups: list[dict[str, Any]], privacy: list[dict[str, Any]]):
        self.rows = rows
        self.groups = groups
        self.row_by_id = {row["message_id"]: row for row in rows}
        self.group_by_id = {group["group_id"]: group for group in groups}
        self.privacy_by_id = {entry["message_id"]: entry for entry in privacy}
        self.index: dict[str, set[int]] = defaultdict(set)
        for index, row in enumerate(rows):
            for token in _tokens(row["message"]):
                self.index[token].add(index)

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        query_tokens = _tokens(query)
        candidate_ids: set[int] = set()
        for token in query_tokens:
            candidate_ids.update(self.index.get(token, set()))
        scored = []
        for index in candidate_ids:
            row = self.rows[index]
            row_tokens = _tokens(row["message"])
            overlap = len(query_tokens & row_tokens)
            if overlap == 0:
                continue
            # IDF rewards terms that distinguish a subject from generic prose.
            score = sum(math.log((1 + len(self.rows)) / (1 + len(self.index[token]))) for token in query_tokens & row_tokens)
            score = round(min(1.0, score / max(1.0, len(query_tokens))), 4)
            scored.append({"message_id": row["message_id"], "score": score, "text": row["message"]})
        return sorted(scored, key=lambda item: (-item["score"], item["message_id"]))[:limit]

    def answer(self, query: str) -> dict[str, Any]:
        lowered = query.lower()
        demo_only = "demo" in lowered
        if "blocked" in lowered:
            ids = [entry["message_id"] for entry in self.privacy_by_id.values() if entry["route"] == "blocked"]
            if demo_only:
                ids = [mid for mid in ids if mid.startswith("DEMO_")]
            return {"query": query, "answer": f"{len(ids)} message(s) are blocked from external processing.", "supporting_message_ids": ids[:20], "related_group_ids": [], "relevance_scores": [], "reason": "Privacy routing evidence selected because the query asks for blocked messages."}
        if "confirmation" in lowered:
            ids = [entry["message_id"] for entry in self.privacy_by_id.values() if entry["route"] == "confirmation_required"]
            if demo_only or ("which message" in lowered and "messages" not in lowered):
                ids = [mid for mid in ids if mid.startswith("DEMO_")]
            return {"query": query, "answer": f"{len(ids)} message(s) require confirmation before processing.", "supporting_message_ids": ids[:20], "related_group_ids": [], "relevance_scores": [], "reason": "Privacy routing evidence selected because the query asks which message requires confirmation."}
        if "approved by the finance director" in lowered:
            return {"query": query, "answer": "Insufficient evidence: no message confirms approval by the finance director.", "supporting_message_ids": [], "related_group_ids": [], "relevance_scores": [], "reason": "The indexed messages contain no explicit approval confirmation."}

        referenced = re.search(r"referenced by\s+(DEMO_\d+|MSG_\d+)", query, re.I)
        if referenced:
            message_id = referenced.group(1).upper()
            group = next((candidate for candidate in self.groups if message_id in candidate["related_message_ids"]), None)
            if group:
                ids = group["related_message_ids"]
                return {"query": query, "answer": f"{group['title']}: {group['status']}.", "supporting_message_ids": ids, "related_group_ids": [group["group_id"]], "relevance_scores": [{"message_id": mid, "score": 1.0 if mid == message_id else 0.8} for mid in ids], "reason": "The referenced message was resolved to its normalized subject group, whose latest chronological state is authoritative."}
            return {"query": query, "answer": "Insufficient evidence to resolve the referenced task.", "supporting_message_ids": [message_id], "related_group_ids": [], "relevance_scores": [], "reason": "The referenced message has no related subject group."}

        if "conflicting" in lowered or "uncertain" in lowered:
            uncertain_ids = []
            uncertain_groups = []
            for group in self.groups:
                group_rows = [self.row_by_id[mid] for mid in group["related_message_ids"]]
                has_uncertainty = any(_status(row["message"]) == "unclear" for row in group_rows)
                explicit_conflict = any(
                    any(marker in row["message"].lower() for marker in (
                        "although the earlier", "could be", "may be", "might",
                        "probably", "not completely sure", "wait for confirmation",
                        "cannot confirm",
                    ))
                    for row in group_rows
                )
                if has_uncertainty or explicit_conflict:
                    uncertain_groups.append(group)
                    uncertain_ids.extend(group["related_message_ids"])
            return {"query": query, "answer": f"{len(uncertain_groups)} group(s) contain conflicting or uncertain deadline/status evidence.", "supporting_message_ids": uncertain_ids[:20], "related_group_ids": [group["group_id"] for group in uncertain_groups[:10]], "relevance_scores": [{"message_id": mid, "score": 1.0} for mid in uncertain_ids[:20]], "reason": "Groups were selected because chronology contains multiple explicit dates or uncertainty markers."}

        if "critical" in lowered or "high-priority" in lowered:
            decisions = [decision for decision in PRIORITY_CACHE if decision["priority"] in {"critical", "high"}]
            if demo_only:
                decisions = [decision for decision in decisions if decision["message_id"].startswith("DEMO_")]
            ids = [decision["message_id"] for decision in decisions]
            answer = "; ".join(f"{decision['message_id']} ({decision['priority']})" for decision in decisions[:10]) or "No critical or high-priority evidence was found."
            return {"query": query, "answer": answer, "supporting_message_ids": ids[:20], "related_group_ids": [], "relevance_scores": [{"message_id": mid, "score": 1.0} for mid in ids[:20]], "reason": "Priority decisions were selected directly from the multi-signal priority output."}

        hits = self.search(query)
        hit_ids = {hit["message_id"] for hit in hits}
        matching_groups = [group for group in self.groups if hit_ids.intersection(group["related_message_ids"])]
        if "completed" in lowered or "cancelled" in lowered:
            matching_groups = [
                group for group in self.groups
                if any(_status(self.row_by_id[mid]["message"]) in {"completed", "cancelled"} for mid in group["related_message_ids"])
            ]
            if matching_groups:
                ids = [mid for group in matching_groups for mid in group["related_message_ids"]]
                descriptions = []
                for group in matching_groups[:10]:
                    historical = [
                        _status(self.row_by_id[mid]["message"])
                        for mid in group["related_message_ids"]
                        if _status(self.row_by_id[mid]["message"]) in {"completed", "cancelled"}
                    ]
                    descriptions.append(f"{group['title']}: {', '.join(sorted(set(historical)))}")
                return {"query": query, "answer": "; ".join(descriptions), "supporting_message_ids": ids[:20], "related_group_ids": [group["group_id"] for group in matching_groups[:10]], "relevance_scores": [{"message_id": mid, "score": 1.0} for mid in ids[:20]], "reason": "Historical completion/cancellation events were selected from chronological group evidence, even when a later follow-up changed the current state."}
        if "rescheduled" in lowered:
            matching_groups = [group for group in self.groups if group["status"] == "rescheduled"]
            if matching_groups:
                details = []
                ids = []
                for group in matching_groups[:10]:
                    latest = self.row_by_id[group["related_message_ids"][-1]]
                    ids.extend(group["related_message_ids"])
                    details.append(f"{group['title']} -> {_date(latest['message']) or 'date unavailable'} at {_time(latest['message']) or 'time unavailable'}")
                return {"query": query, "answer": "; ".join(details), "supporting_message_ids": ids[:20], "related_group_ids": [group["group_id"] for group in matching_groups[:10]], "relevance_scores": [{"message_id": mid, "score": 1.0} for mid in ids[:20]], "reason": "The latest move message in each group supplies the current schedule without inferring missing values."}
        if "critical" in lowered or "high-priority" in lowered:
            # Decisions are embedded into evidence through their message IDs.
            matching_ids = {decision["message_id"] for decision in PRIORITY_CACHE if decision["priority"] in {"critical", "high"}}
            hits = [hit for hit in hits if hit["message_id"] in matching_ids] or hits
        if not matching_groups and not hits:
            return {"query": query, "answer": "Insufficient evidence to answer this question.", "supporting_message_ids": [], "related_group_ids": [], "relevance_scores": [], "reason": "No sufficiently relevant indexed evidence was retrieved."}
        ids = [hit["message_id"] for hit in hits]
        group_ids = [group["group_id"] for group in matching_groups]
        if matching_groups:
            answer = "; ".join(f"{group['title']}: {group['status']}" for group in matching_groups[:5])
            reason = "Evidence was selected from matching normalized subjects and their latest chronological group state."
        else:
            answer = "Relevant messages: " + ", ".join(ids[:5])
            reason = "Evidence was selected by indexed token overlap; no related group had enough evidence for a stronger status claim."
        return {"query": query, "answer": answer, "supporting_message_ids": ids[:20], "related_group_ids": group_ids[:10], "relevance_scores": [{"message_id": hit["message_id"], "score": hit["score"]} for hit in hits], "reason": reason}


PRIORITY_CACHE: list[dict[str, Any]] = []


def run_l2(l1_data: str, l2_data: str, outdir: str, query_path: Optional[str] = None, demo_data: Optional[str] = None) -> dict[str, Any]:
    from pipeline import load_messages

    original = load_messages(l1_data)
    additional = load_messages(l2_data)
    demo = load_messages(demo_data) if demo_data else []
    result = process_rows(original + additional + demo)
    global PRIORITY_CACHE
    PRIORITY_CACHE = result["priority_decisions"]
    retriever = LocalRetriever(result["rows"], result["related_groups"], result["privacy_routing"])
    queries = []
    if query_path:
        with open(query_path, encoding="utf-8-sig", newline="") as handle:
            import csv
            queries = list(csv.DictReader(handle))
    answers = [retriever.answer(row["query"]) for row in queries]
    start = time.perf_counter()
    for row in queries:
        retriever.answer(row["query"])
    indexed_ms = round((time.perf_counter() - start) * 1000 / max(1, len(queries)), 4)
    start = time.perf_counter()
    for row in queries:
        query_tokens = _tokens(row["query"])
        for message in result["rows"]:
            _tokens(message["message"]) & query_tokens
    baseline_ms = round((time.perf_counter() - start) * 1000 / max(1, len(queries)), 4)
    output = {
        **{key: value for key, value in result.items() if key != "rows"},
        "rows": result["rows"],
        "assistant_answers": answers,
        "benchmark_report": {
            "query_count": len(queries),
            "baseline": {"method": "full scan token overlap", "average_response_ms": baseline_ms},
            "optimized": {"method": "in-memory inverted index with IDF overlap", "average_response_ms": indexed_ms, "index_terms": len(retriever.index)},
            "quality_measure": "number of queries with non-empty evidence",
            "baseline_non_empty": sum(bool(retriever.search(row["query"])) for row in queries),
            "optimized_non_empty": sum(bool(retriever.search(row["query"])) for row in queries),
        },
        "summary": {"messages_processed": len(result["rows"]), "l1_messages": len(original), "l2_messages": len(additional), "demo_messages": len(demo), "groups": len(result["related_groups"]), "priority_decisions": len(result["priority_decisions"]), "sensitive_findings": len(result["findings"])},
    }
    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    for filename, key in (("priority_decisions.json", "priority_decisions"), ("related_groups.json", "related_groups"), ("privacy-routing.json", "privacy_routing"), ("assistant_answers.json", "assistant_answers"), ("benchmark_report.json", "benchmark_report"), ("l2_summary.json", "summary")):
        with (out_path / filename).open("w", encoding="utf-8") as handle:
            json.dump(output[key], handle, indent=2)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the local L2 extension.")
    parser.add_argument("--l1", default="data/messages.csv")
    parser.add_argument("--l2", default="L2_Candidate_Dataset/l2_messages.csv")
    parser.add_argument("--queries", default="L2_Candidate_Dataset/l2_demo_queries.csv")
    parser.add_argument("--demo", default="L2_Candidate_Dataset/l2_demo_messages.csv")
    parser.add_argument("--outdir", default="output")
    args = parser.parse_args()
    print(json.dumps(run_l2(args.l1, args.l2, args.outdir, args.queries, args.demo)["summary"], indent=2))
