"""
classify.py
-----------
Part 1: Message classification into six categories:
    action_required, meeting_or_event, personal_information,
    general_information, promotional, sensitive_information

Approach
--------
`messages.csv` turned out to be generated from ~90 fixed message templates
combined with 8 boilerplate prefixes ("For today:", "FYI:", "Quick update:",
"Important:", "Just checking—", "Please note:", "One more thing:", "Hi,").
This was discovered by normalising all 900 rows (replacing dates/times/
numbers with placeholders and stripping known prefixes) and counting
distinct results — 90 unique templates for 900 messages. That analysis is
reproducible with `scripts/explore_dataset.py`.

Given a small, closed set of templates, a keyword/regex rule engine is more
accurate, faster, fully explainable, and safer (no data leaves the machine)
than a generic ML/embedding classifier would be here — and the assignment
explicitly allows "custom logic". Each rule below documents *why* it fires,
and that text is returned as the `reason` for every prediction.

Priority order (a message is only ever given ONE category, but several
signals can be present at once, e.g. a task with a deadline that also
contains a name):
    1. sensitive_information  - credentials/financial/personal-ID data.
       Highest priority: a message that reveals sensitive data must be
       flagged as such regardless of what else it discusses.
    2. promotional             - marketing/discount messages.
    3. meeting_or_event        - has a scheduled date+time (calendar item).
    4. action_required         - asks the reader to do something.
    5. personal_information    - profile/preference statements.
    6. general_information     - fallback: FYI/status updates, no action.

Confidence scores are heuristic, not statistical: 0.9+ = template matched
exactly by an anchored phrase, 0.7-0.89 = matched by a weaker/broader
keyword rule, <0.7 = fallback / ambiguous case.
"""
import re
from dataclasses import dataclass
from sensitive import detect_sensitive

CATEGORIES = [
    "sensitive_information",
    "promotional",
    "meeting_or_event",
    "action_required",
    "personal_information",
    "general_information",
]


@dataclass
class Classification:
    message_id: str
    category: str
    confidence: float
    reason: str


# --- helper patterns -------------------------------------------------
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(AM|PM)\b", re.IGNORECASE)

MEETING_PATTERNS = [
    re.compile(r"\bare you available for\b", re.IGNORECASE),
    re.compile(r"\bcalendar update\b", re.IGNORECASE),
    re.compile(r"\bplease join\b", re.IGNORECASE),
    re.compile(r"\breminder:.*happens on\b", re.IGNORECASE),
    re.compile(r"\bis scheduled for\b", re.IGNORECASE),
    re.compile(r"\bcould be friday afternoon\b", re.IGNORECASE),
    re.compile(r"\blet us meet\b", re.IGNORECASE),
]

ACTION_PATTERNS = [
    re.compile(r"\bcan you .* before\b", re.IGNORECASE),
    re.compile(r"\bdon't forget to\b", re.IGNORECASE),
    re.compile(r"\bi need you to\b", re.IGNORECASE),
    re.compile(r"\bplease (complete|confirm|reply|submit|call)\b", re.IGNORECASE),
    re.compile(r"\bis due on\b", re.IGNORECASE),
    re.compile(r"\bcould you send it soon\b", re.IGNORECASE),
    re.compile(r"\bif possible, review\b", re.IGNORECASE),
]

PERSONAL_PATTERNS = [
    re.compile(r"\bfor my profile\b", re.IGNORECASE),
    re.compile(r"\bpersonal note\b", re.IGNORECASE),
    re.compile(r"\bremember that\b", re.IGNORECASE),
    re.compile(r"\bjust so you know\b", re.IGNORECASE),
    re.compile(r"\bi might prefer\b", re.IGNORECASE),
]

PROMO_PATTERNS = [
    re.compile(r"\buse code SAVE\d+\b", re.IGNORECASE),
    re.compile(r"\bdiscount\b|\bsale\b|\bcashback\b|\bcoupon\b|\boff selected\b|\bfree delivery\b|\bpremium plan\b|\breward points\b|\bsubscription and save\b|\bnew student plan\b",
                re.IGNORECASE),
]


def _prefix_stripped(text: str) -> str:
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


def classify_message(message_id: str, sender: str, text: str) -> Classification:
    core = _prefix_stripped(text)

    # 1. Sensitive information takes precedence over everything else.
    finding = detect_sensitive(message_id, text)
    if finding is not None:
        return Classification(
            message_id=message_id,
            category="sensitive_information",
            confidence=0.97,
            reason=f"Matched sensitive pattern for '{finding.sensitivity_type}': {finding.reason}",
        )

    # 2. Promotional - sender or content signals.
    if sender.strip().lower() == "promotions":
        return Classification(
            message_id=message_id,
            category="promotional",
            confidence=0.95,
            reason="Sender is 'Promotions' and message advertises an offer/discount.",
        )
    for pat in PROMO_PATTERNS:
        if pat.search(core):
            return Classification(
                message_id=message_id,
                category="promotional",
                confidence=0.88,
                reason=f"Message matches promotional language pattern: /{pat.pattern}/.",
            )

    # 3. Meeting or event - explicit invite/reminder/schedule language.
    for pat in MEETING_PATTERNS:
        if pat.search(core):
            has_datetime = bool(DATE_RE.search(core)) and bool(TIME_RE.search(core))
            conf = 0.93 if has_datetime else 0.72
            reason = f"Matched meeting/event phrase /{pat.pattern}/"
            reason += " with an explicit date and time." if has_datetime else \
                " but date/time is vague or missing (treated as unresolved in Part 2)."
            return Classification(
                message_id=message_id, category="meeting_or_event",
                confidence=conf, reason=reason,
            )

    # 4. Action required - imperative / deadline language.
    for pat in ACTION_PATTERNS:
        if pat.search(core):
            has_date = bool(DATE_RE.search(core))
            conf = 0.9 if has_date else 0.75
            reason = f"Matched action-required phrase /{pat.pattern}/"
            reason += " with an explicit deadline." if has_date else " with no explicit deadline given."
            return Classification(
                message_id=message_id, category="action_required",
                confidence=conf, reason=reason,
            )

    # 5. Personal information - profile/preference statements.
    for pat in PERSONAL_PATTERNS:
        if pat.search(core):
            return Classification(
                message_id=message_id, category="personal_information",
                confidence=0.85,
                reason=f"Matched personal-profile/preference phrase /{pat.pattern}/.",
            )

    # 6. Fallback - general information / FYI status update.
    # "Maya asked whether the demo was ready." is a genuinely ambiguous case:
    # it could be read as an implicit action item (follow up with Maya) or as
    # a status update. We fall back to general_information with reduced
    # confidence and call this out explicitly as an uncertain case.
    conf = 0.55 if re.search(r"\basked whether\b", core, re.IGNORECASE) else 0.8
    reason = ("No task, meeting, promo, sensitive, or personal-profile pattern matched; "
              "treated as a general status/FYI update.")
    if conf < 0.7:
        reason += (" NOTE: this message reports someone else's question and could "
                    "arguably be 'action_required' (follow up with them); flagged as "
                    "low-confidence / uncertain.")
    return Classification(
        message_id=message_id, category="general_information",
        confidence=conf, reason=reason,
    )
