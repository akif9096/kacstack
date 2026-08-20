# Message Intelligence System — L1 Assignment

A local, rule-based pipeline that reads `messages.csv` (900 fictional
messages) and produces three structured outputs:

1. **Classification** — every message into one of six categories.
2. **Task/Event extraction** — structured tasks and meetings/events.
3. **Sensitive-information detection & masking** — flags and redacts
   credentials, financial data, IDs, addresses, and health info.

A Streamlit UI (`app.py`) demonstrates all three parts interactively.
Everything runs locally — **no message text is ever sent to an external
API or AI service.**

---

## Why a rule-based approach (not an ML model or an external LLM)

Before writing any classifier, I ran `scripts/explore_dataset.py`, which
normalises every message (strips known boilerplate prefixes like `FYI:`,
`Important:`, `Can you help?`; replaces dates/times/numbers with
placeholders) and counts distinct results:

```
Total messages: 900
Distinct templates after normalisation: 90 (approx.)
```

The 900 messages are generated from roughly **90 fixed content templates**
crossed with **8 boilerplate prefixes**. Given a small, closed template
set, hand-written regex/keyword rules are:

- **More accurate** than a generic classifier for this specific dataset,
  since the patterns are exact and known.
- **Fully explainable** — every prediction includes the exact phrase/rule
  that fired, satisfying the "must understand and explain everything
  submitted" requirement.
- **Safer** — no data leaves the machine, no API keys, no risk of an
  external service logging sensitive content.
- **Explicitly allowed** — the assignment permits "traditional
  machine-learning methods, local embeddings, lightweight models,
  open-source libraries, or custom logic."

This is a deliberate design decision for *this* dataset, not a general
claim that rules beat ML — see **Limitations** for where this would break.

---

## Part 1 — Classification (`src/classify.py`)

Each message is normalised (prefix stripped) and checked against ordered
rule groups. **First match wins**, in this priority order:

1. `sensitive_information` — always wins if a sensitive pattern is found
   (Part 3 logic), regardless of anything else in the message.
2. `promotional` — sender is `Promotions`, or the text matches discount/
   sale/coupon language (`use code SAVE\d+`, "flash sale", etc.).
3. `meeting_or_event` — invite/reminder/scheduling language
   ("Calendar update", "is scheduled for", "Please join", "Reminder: ...
   happens on", etc.).
4. `action_required` — imperative/deadline language ("Can you ... before",
   "I need you to ... by", "Don't forget to ...; deadline is", etc.).
5. `personal_information` — profile/preference statements ("For my
   profile,", "Personal note:", "Remember that", "Just so you know").
6. `general_information` — fallback: FYI/status updates with no action,
   deadline, or personal/sensitive content.

Every result includes a `confidence` score (0.55–0.97, heuristic — higher
means an exact anchored phrase matched; lower means a weaker/fallback
match) and a `reason` string naming the exact rule that fired.

**Overlap handling:** some messages could plausibly fit more than one
category (e.g. a task with a deadline that is also, technically, an
"event"). The priority order above is the tie-breaker, and is documented
so a reviewer can see exactly why a borderline message landed where it did.

---

## Part 2 — Task/Event extraction (`src/extract.py`)

Only messages classified `action_required` (→ `type: "task"`) or
`meeting_or_event` (→ `type: "event"`) are passed to the extractor. For
each, a small template-specific rule extracts:

| Field | How it's found |
|---|---|
| `title` | Matched from the specific template phrase (e.g. "review the privacy checklist") |
| `description` | The prefix-stripped message text |
| `date` | Regex `\d{4}-\d{2}-\d{2}` in the message — `null` if absent |
| `time` | Regex `HH:MM` or `H AM/PM` — `null` if absent |
| `person` | Only ever an explicitly named person in the text (e.g. "call **Maya**") — `null` otherwise |
| `priority` | See heuristic below |
| `type` | `"task"` or `"event"`, from the Part 1 category |
| `source_message_id` | The originating message ID |

**Priority heuristic** (documented, not hidden):
- `Important:` prefix on the raw message → `high`
- Has a date **and** it falls within 3 days of the message timestamp →
  `high`
- Has a date further out → `medium`
- No resolvable date at all → `low`

**Hard rule: nothing is guessed.** If a date, time, or person isn't
explicitly present in the message text, the field is stored as `null`
(JSON `null`), never inferred or defaulted. Examples of this in the output:
`MSG_0037` ("The review could be Friday afternoon") and `MSG_0350` ("Let
us meet sometime next week") both get `date: null, time: null` — "Friday
afternoon" and "sometime next week" are not resolvable dates.

---

## Part 3 — Sensitive information detection & masking (`src/sensitive.py`)

Ten anchored regex rules detect: passwords, OTPs, auth/access tokens,
account recovery codes, payment card numbers, bank account numbers,
personal identification numbers, private home addresses, private phone
numbers, and health/test-result information. Each match:

1. Captures **only the sensitive value** (never the whole message).
2. Produces a `masked_text` version with the value replaced by
   `[REDACTED]` — a fixed placeholder that reveals no length or format
   information about the original value.
3. Assigns a `risk` level (`high` for credentials/financial/auth data,
   `medium` for IDs/addresses/health data) and a `recommended_action`
   (`do_not_store`, `ask_for_confirmation`, or
   `do_not_send_to_external_service`).

`sensitive_information`-classified messages in Part 1 always come from
this same detector, so Part 1 and Part 3 are consistent by construction.

**Masking discipline:** the pipeline, the Streamlit app, and this README
never print or log an unmasked sensitive value. `sensitive.py` is the only
module that reads a raw sensitive value, and it does so only to compute
the redaction span — the raw value itself is discarded immediately after.

---

## Project structure

```
.
├── app.py                     # Streamlit demo UI
├── requirements.txt
├── data/                      # messages.csv, mandatory_demo_ids.csv (gitignored — see below)
├── src/
│   ├── classify.py            # Part 1
│   ├── extract.py             # Part 2
│   ├── sensitive.py           # Part 3
│   └── pipeline.py            # runs all three parts end-to-end, writes output/
├── scripts/
│   └── explore_dataset.py     # reproduces the template-count analysis above
└── output/                    # generated JSON (classifications, tasks_events, sensitive_report, summary)
```

## Running it

```bash
pip install -r requirements.txt

# Generate all three JSON outputs
python src/pipeline.py --data data/messages.csv --outdir output

# Interactive demo
streamlit run app.py
```

## L2 extension

L2 extends the same L1 classifier, extractor, and sensitive-data detector;
it does not create a separate application. The runner processes the original
900 rows, then `l2_messages.csv`, then the unseen demo batch in chronological
order:

```bash
python src/l2.py --l1 data/messages.csv \
  --l2 L2_Candidate_Dataset/l2_messages.csv \
  --demo L2_Candidate_Dataset/l2_demo_messages.csv \
  --queries L2_Candidate_Dataset/l2_demo_queries.csv --outdir output
```

The supplied L2 datasets are ignored by Git and must not be committed.

### Priority and state updates

`src/l2.py` assigns `critical`, `high`, `medium`, or `low` using multiple
signals: overdue/today/tomorrow deadlines, urgency, important prefixes,
response requirements, event category, sensitivity risk, and completion or
cancellation state. Every decision includes `message_id`, stable `item_id`,
signals, reason, and a heuristic confidence. Later chronological messages
update the related group state and can change the current deadline, schedule,
or status.

### Related-message grouping

Messages are normalized to explicit subject phrases (for example, `upload the
assignment` or `the internship orientation`). Groups are built in timestamp
order, and follow-ups, cancellations, completion notices, moved schedules,
and uncertainty markers update the same group. This produces
`output/related_groups.json` with the group title, message IDs, item IDs,
current status, latest explicit date, summary, and confidence.

### Retrieval and assistant

The assistant uses a local in-memory inverted index over masked message text.
Token overlap is weighted with IDF-like scores, then related groups and
chronological status are used to answer questions. It returns the answer,
supporting message IDs, group IDs, relevance scores, and an evidence reason.
If no explicit evidence supports a conclusion, it returns an insufficient-
evidence answer instead of guessing. The eight supplied demo queries are
written to `output/assistant_answers.json`.

### Privacy-aware routing

Messages with high-risk credentials or financial/authentication data are
`blocked`; medium-risk address, phone, ID, or health data are
`confirmation_required`; messages without a sensitive match are `local`.
Sensitive values are masked by the existing L1 detector before any display,
indexing, or output. Routing decisions are written to
`output/privacy-routing.json`.

### Benchmark and optimization

The optimized component is retrieval: a full-scan token baseline is compared
with the in-memory inverted index using the supplied demo queries. The report
records measured average response time, index-term count, and non-empty
evidence counts in `output/benchmark_report.json`. Timings are device-local
and should be reported with the Python version and machine used for the demo;
they are not a universal benchmark.

### L2 generated files

- `output/priority_decisions.json`
- `output/related_groups.json`
- `output/privacy-routing.json`
- `output/assistant_answers.json`
- `output/benchmark_report.json`
- `output/l2_summary.json`

The Streamlit UI exposes these as L2 tabs and accepts private uploads for the
L1, L2, and demo files. No dataset is required in the public repository.

## Deployment note (dataset privacy)

Per the assignment rules, `data/messages.csv` is **excluded from the public
GitHub repository** via `.gitignore`. The Streamlit app supports uploading
the CSV at runtime instead (sidebar file uploader), so the cloud-hosted
demo works without the raw dataset ever being committed or made public.

---

## Assumptions & limitations

- **Assumption:** the only signals available are the four CSV columns
  (`message_id`, `timestamp`, `sender`, `message`). No external knowledge
  about senders (e.g. "is Promotions always non-sensitive?") was assumed
  beyond what's directly observable in the data.
- **Assumption:** "person involved" in Part 2 means a person *named inside
  the message text*, not the `sender` column — the sender is already a
  separate field, and inferring "person = sender" would sometimes be wrong
  (e.g. an FYI message from Neha about someone else's meeting).
- **Limitation — closed-template dependency:** the rule engine is tuned to
  this dataset's ~90 templates. New phrasings not seen during analysis
  (e.g. a differently worded deadline reminder) would likely fall through
  to `general_information` with reduced confidence rather than being
  misclassified confidently — but they would need a new rule to be
  extracted correctly by Part 2. A production system facing open-ended,
  free-text messages would need a statistical/embedding-based classifier
  as a fallback beneath the rule layer.
- **Limitation — ambiguous messages:** `MSG_0039` ("Maya asked whether the
  demo was ready.") is a genuine edge case — it could reasonably be
  `action_required` (follow up with Maya) or `general_information` (status
  report). The classifier assigns `general_information` with a lowered
  confidence (0.55) and flags the ambiguity explicitly in its `reason`
  field, rather than guessing confidently either way.
- **Limitation — priority heuristic is simple.** It only looks at the
  `Important:` prefix and how close the deadline is; it doesn't account
  for e.g. sender seniority or task type, which a real system might.
- **Limitation — masking uses a single fixed placeholder** (`[REDACTED]`)
  rather than partial masking (e.g. showing last 4 digits of a card). This
  is the safer default per the assignment's "sensitive values must not
  appear in generated logs/screenshots" rule, at the cost of losing
  format-preserving hints a downstream system might want.

## AI-tool usage declaration

This solution was developed with AI coding assistance for code review,
implementation suggestions, and documentation drafting. All logic was
reviewed and executed locally against the supplied L1, L2, and demo files.
No external AI API is called at runtime: classification, grouping, retrieval,
privacy routing, and masking run locally with no network calls.
