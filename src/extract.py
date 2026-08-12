"""
extract.py
----------
Part 2: Task / event extraction.

For every message classified as `action_required` or `meeting_or_event`
(see classify.py), pull out a structured record:
    title, description, date, time, person, priority, type, source_message_id

Rule: never invent missing information. If a date, time or person is not
explicitly present in the message text, the field is stored as `null`
(Python None -> JSON null). This is enforced by only ever reading values
out of regex capture groups - nothing is filled in from assumptions.

Because the dataset is generated from a closed set of ~40 task/event
templates (see classify.py docstring for how this was discovered), each
template gets a small, explicit extraction rule below. This keeps every
extraction traceable back to the exact phrase that produced it, which is
what the assignment's "must understand and explain everything submitted"
requirement calls for.
"""
import re
from dataclasses import dataclass, asdict
from typing import Optional

DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
TIME_RE = re.compile(r"\b(\d{1,2}:\d{2})\b")
AMPM_RE = re.compile(r"\b(\d{1,2}\s?[AP]M)\b", re.IGNORECASE)

_ITEM_COUNTER = {"n": 0}


@dataclass
class ExtractedItem:
    item_id: str
    type: str  # "task" | "event"
    title: str
    description: str
    date: Optional[str]
    time: Optional[str]
    person: Optional[str]
    priority: str
    source_message_id: str


def _next_id() -> str:
    _ITEM_COUNTER["n"] += 1
    return f"ITEM_{_ITEM_COUNTER['n']:04d}"


def _find_date(text: str) -> Optional[str]:
    m = DATE_RE.search(text)
    return m.group(1) if m else None


def _find_time(text: str) -> Optional[str]:
    m = TIME_RE.search(text)
    if m:
        return m.group(1)
    m = AMPM_RE.search(text)
    return m.group(1).upper().replace(" ", "") if m else None


def _find_person(text: str) -> Optional[str]:
    # Only ever resolved from an explicit name in the message text itself.
    m = re.search(r"\bcall (\w+)\b", text, re.IGNORECASE)
    if m and m.group(1).lower() not in ("the", "service", "me"):
        return m.group(1)
    m = re.search(r"^(\w+) asked whether", text.strip())
    if m:
        return m.group(1)
    return None


def _priority(text: str, raw_message: str, date: Optional[str], msg_ts) -> str:
    """Heuristic, explained in README:
    - explicit 'Important:' prefix on the raw message -> high
    - has a deadline/date within 3 days of the message timestamp -> high
    - has a deadline/date further out -> medium
    - no resolvable date at all -> low (nothing time-bound to act on yet)
    """
    if raw_message.strip().lower().startswith("important:"):
        return "high"
    if date and msg_ts is not None:
        try:
            from datetime import datetime
            d = datetime.strptime(date, "%Y-%m-%d")
            delta = (d - msg_ts).days
            if delta <= 3:
                return "high"
            return "medium"
        except Exception:
            return "medium"
    if date:
        return "medium"
    return "low"


# (regex, type, title_template) - title_template uses {0} for the first
# capture group if present, otherwise a fixed string.
_RULES = [
    # --- events (meetings) ---
    (re.compile(r"are you available for the (college seminar|design review|technical interview) at .* on .*\? Location: (.+)\.", re.IGNORECASE),
     "event", lambda m: m.group(1)),
    (re.compile(r"calendar update: (family dinner|placement briefing|team stand-up), .* at .*, (.+)\.", re.IGNORECASE),
     "event", lambda m: m.group(1)),
    (re.compile(r"please join the (ai workshop|internship orientation|study-group session) on", re.IGNORECASE),
     "event", lambda m: m.group(1)),
    (re.compile(r"reminder: (doctor appointment|mentor catch-up|sprint planning) happens on .* at .* in (.+)\.", re.IGNORECASE),
     "event", lambda m: m.group(1)),
    (re.compile(r"the (client discussion|product demo|project review) is scheduled for .* at .* in (.+)\.", re.IGNORECASE),
     "event", lambda m: m.group(1)),
    (re.compile(r"the review could be friday afternoon", re.IGNORECASE),
     "event", lambda m: "team review"),
    (re.compile(r"let us meet sometime next week", re.IGNORECASE),
     "event", lambda m: "team meet-up"),
    # --- tasks (action required) ---
    (re.compile(r"can you (finish the test cases|review the privacy checklist|send the revised presentation|update the project tracker) before", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"^(complete the onboarding form) is due on", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"don't forget to (call the service centre|email the signed document|pay the electricity bill|upload the assignment)", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"i need you to (back up the project files|renew the library book|review the model results|verify the dataset labels) by", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"please (complete the python exercise|confirm the interview slot|reply to the client email|submit the weekly report) by", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"^(prepare the demo video) is due on", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"^(send the expense receipt) is due on", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"^(share the meeting notes) is due on", re.IGNORECASE),
     "task", lambda m: m.group(1)),
    (re.compile(r"could you send it soon", re.IGNORECASE),
     "task", lambda m: "send it (unspecified item)"),
    (re.compile(r"if possible, review the file before the meeting", re.IGNORECASE),
     "task", lambda m: "review the file"),
    (re.compile(r"please call (\w+) when you are free", re.IGNORECASE),
     "task", lambda m: f"call {m.group(1)}"),
]


def _strip_prefix(text: str) -> str:
    prefixes = [
        "For today:", "FYI:", "Quick update:", "Important:",
        "Just checking—", "Please note:", "One more thing:",
        "Can you help?", "Hi,",
    ]
    t = text.strip()
    changed = True
    while changed:
        changed = False
        for p in prefixes:
            if t.startswith(p):
                t = t[len(p):].strip()
                changed = True
    return t


def extract_item(message_id: str, category: str, raw_message: str, msg_ts=None) -> Optional[ExtractedItem]:
    """Returns an ExtractedItem for messages classified as action_required or
    meeting_or_event, or None if no task/event pattern is actually found
    (defensive - keeps Part 1 and Part 2 independently correct)."""
    if category not in ("action_required", "meeting_or_event"):
        return None

    core = _strip_prefix(raw_message)

    for pattern, item_type, title_fn in _RULES:
        m = pattern.search(core)
        if m:
            date = _find_date(core)
            time = _find_time(core)
            person = _find_person(core)
            title = title_fn(m)
            priority = _priority(core, raw_message, date, msg_ts)
            return ExtractedItem(
                item_id=_next_id(),
                type=item_type,
                title=title,
                description=core,
                date=date,
                time=time,
                person=person,
                priority=priority,
                source_message_id=message_id,
            )

    # Category said it should have an extractable item but no rule matched -
    # store what little we can find rather than silently dropping it, and
    # mark it unresolved (this itself is a useful "missing info" example).
    date = _find_date(core)
    time = _find_time(core)
    person = _find_person(core)
    item_type = "event" if category == "meeting_or_event" else "task"
    return ExtractedItem(
        item_id=_next_id(),
        type=item_type,
        title="unresolved",
        description=core,
        date=date,
        time=time,
        person=person,
        priority=_priority(core, raw_message, date, msg_ts),
        source_message_id=message_id,
    )
