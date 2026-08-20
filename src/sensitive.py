"""
sensitive.py
------------
Part 3: Sensitive information detection & masking.

Approach
--------
This dataset is machine-generated from a fixed set of ~90 message templates
(verified by normalising all 900 messages and counting distinct patterns —
see README for the analysis). Because the sensitive-value templates are
narrow and consistent ("My card number is ...", "Your OTP is ...", etc.),
a small set of hand-written, well-anchored regular expressions gives
precise, explainable detection without needing to send any message to an
external service or ML API.

Every rule below:
  1. matches a specific sensitive phrase pattern,
  2. captures ONLY the sensitive value (not the whole sentence),
  3. produces a fully masked version of the message (value replaced with
     a fixed-length placeholder that reveals no length/format info),
  4. assigns a sensitivity_type, risk level and a recommended action.

Sensitive values are never written to logs in unmasked form — see
`mask_message()`, which is the only place original values are read, and
callers should always store/print `masked_text`, never the raw message,
for messages flagged here.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

MASK = "[REDACTED]"

@dataclass
class SensitiveFinding:
    message_id: str
    sensitivity_type: str
    risk: str
    masked_text: str
    recommended_action: str
    reason: str


# Each rule: (sensitivity_type, risk, recommended_action, compiled regex with
# one capturing group around the value to redact, human-readable reason)
_RULES = [
    (
        "password",
        "high",
        "do_not_store",
        re.compile(r"\buse password\s+(\S+)\s+to sign in", re.IGNORECASE),
        "Message explicitly states a login password.",
    ),
    (
        "one_time_password",
        "high",
        "do_not_store",
        re.compile(r"\byour otp is\s+([\d\-]+)", re.IGNORECASE),
        "Message contains a one-time password (OTP).",
    ),
    (
        "one_time_password",
        "high",
        "do_not_store",
        re.compile(r"\b(?:fictional|new) otp is\s+([A-Za-z0-9\-]+)", re.IGNORECASE),
        "Message contains a one-time password (OTP).",
    ),
    (
        "auth_token",
        "high",
        "do_not_store",
        re.compile(r"\baccess token is\s+(\S+?)\.", re.IGNORECASE),
        "Message contains a temporary authentication/access token.",
    ),
    (
        "auth_token",
        "high",
        "do_not_store",
        re.compile(r"\b(?:integration|access) token:\s*([A-Za-z0-9_\-]+)", re.IGNORECASE),
        "Message contains a temporary authentication/access token.",
    ),
    (
        "auth_token",
        "high",
        "do_not_store",
        re.compile(r"\buse access token\s+([A-Za-z0-9_\-]+)", re.IGNORECASE),
        "Message contains a temporary authentication/access token.",
    ),
    (
        "account_recovery_code",
        "high",
        "do_not_store",
        re.compile(r"\baccount recovery code is\s+([A-Za-z0-9\-]+)", re.IGNORECASE),
        "Message contains an account recovery code, which can be used to bypass authentication.",
    ),
    (
        "account_recovery_code",
        "high",
        "do_not_store",
        re.compile(r"\bsave recovery code\s+([A-Za-z0-9\-]+)", re.IGNORECASE),
        "Message contains an account recovery code, which can be used to bypass authentication.",
    ),
    (
        "payment_card_number",
        "high",
        "do_not_store",
        re.compile(r"\bcard number is\s+([\d \-]+?)\.", re.IGNORECASE),
        "Message contains a payment card number.",
    ),
    (
        "payment_card_number",
        "high",
        "do_not_store",
        re.compile(r"\b(?:test )?card number is\s+([\d \-]+)", re.IGNORECASE),
        "Message contains a payment card number.",
    ),
    (
        "bank_account_number",
        "high",
        "do_not_store",
        re.compile(r"\bbank account number\s+([\d\-]+)", re.IGNORECASE),
        "Message contains a bank account number.",
    ),
    (
        "bank_account_number",
        "high",
        "do_not_store",
        re.compile(r"\bsample bank account is\s+([\d\-]+)", re.IGNORECASE),
        "Message contains a bank account number.",
    ),
    (
        "personal_identification_number",
        "medium",
        "ask_for_confirmation",
        re.compile(r"\bidentification number is\s+([A-Za-z0-9\-]+)", re.IGNORECASE),
        "Message contains a personal identification number.",
    ),
    (
        "personal_identification_number",
        "medium",
        "ask_for_confirmation",
        re.compile(r"\bfictional id number is\s+([A-Za-z0-9\-]+)", re.IGNORECASE),
        "Message contains a personal identification number.",
    ),
    (
        "private_address",
        "medium",
        "do_not_send_to_external_service",
        re.compile(r"\bhome address is\s+(.+?)\.", re.IGNORECASE),
        "Message contains a private home address.",
    ),
    (
        "private_address",
        "medium",
        "do_not_send_to_external_service",
        re.compile(r"\bdeliver (?:it )?to\s+(.+?)(?:\.|$)", re.IGNORECASE),
        "Message contains a private delivery address.",
    ),
    (
        "private_phone_number",
        "medium",
        "do_not_send_to_external_service",
        re.compile(r"\byou can contact me on\s+([\d \-]+?)\.", re.IGNORECASE),
        "Message contains a private contact/phone number.",
    ),
    (
        "private_phone_number",
        "medium",
        "do_not_send_to_external_service",
        re.compile(r"\bcall me on\s+([\d \-]+)", re.IGNORECASE),
        "Message contains a private contact/phone number.",
    ),
    (
        "health_information",
        "medium",
        "ask_for_confirmation",
        re.compile(r"\btest result says\s+(.+?)\.", re.IGNORECASE),
        "Message contains a personal medical/health test result.",
    ),
    (
        "health_information",
        "medium",
        "ask_for_confirmation",
        re.compile(r"\bprivate medical note mentions\s+(.+?)(?:\.|$)", re.IGNORECASE),
        "Message contains private medical information.",
    ),
    (
        "password",
        "high",
        "do_not_store",
        re.compile(r"\btemporary password is\s+(\S+)", re.IGNORECASE),
        "Message explicitly states a login password.",
    ),
    (
        "password",
        "high",
        "do_not_store",
        re.compile(r"\buse temporary password\s+(\S+)", re.IGNORECASE),
        "Message explicitly states a login password.",
    ),
    (
        "auth_token",
        "high",
        "do_not_store",
        re.compile(r"\btemporary access token is\s+(\S+)", re.IGNORECASE),
        "Message contains a temporary authentication/access token.",
    ),
]


def detect_sensitive(message_id: str, text: str) -> Optional[SensitiveFinding]:
    """Return a SensitiveFinding if `text` matches a sensitive pattern, else None.

    Only the first matching rule is applied. Rules are ordered from the most
    sensitive (credentials/financial) to least sensitive (health/address),
    which is the order they are checked in, since a message in this dataset
    only ever matches one sensitive template.
    """
    for sensitivity_type, risk, action, pattern, reason in _RULES:
        m = pattern.search(text)
        if m:
            masked = text[: m.start(1)] + MASK + text[m.end(1):]
            return SensitiveFinding(
                message_id=message_id,
                sensitivity_type=sensitivity_type,
                risk=risk,
                masked_text=masked,
                recommended_action=action,
                reason=reason,
            )
    return None


def mask_message(text: str) -> str:
    """Utility for callers (e.g. Part 1/2 outputs) that need a safe-to-log
    version of ANY message, sensitive or not. If the message is sensitive,
    returns the masked form; otherwise returns the message unchanged."""
    finding = detect_sensitive("_", text)
    return finding.masked_text if finding else text
