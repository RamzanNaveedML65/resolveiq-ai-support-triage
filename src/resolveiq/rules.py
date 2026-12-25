"""Transparent routing, urgency and entity rules."""
import re

TEAMS = [
    ("Fraud & Security", r"stolen|compromised|not_recognised|swallowed|passcode|(?<![a-z])pin(?![a-z])|verify|identity"),
    ("Payments & Transfers", r"transfer|payment|top_up|topping|refund|charge|debit|beneficiary"),
    ("Cards & ATM", r"card|atm|cash|contactless|apple_pay"),
    ("Currency & Exchange", r"exchange|currency|fiat|rate"),
]
PATTERNS = {
    "Amount": r"(?:[$£€]|Rs\.?|PKR|USD|GBP|EUR)\s?\d[\d,]*(?:\.\d+)?",
    "Date": r"\b(?:yesterday|today|last week|last month|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b",
    "Card (last 4)": r"(?<=ending )\d{4}|(?<=ending in )\d{4}",
}


def team_for(intent: str) -> str:
    return next((name for name, pattern in TEAMS if re.search(pattern, intent)), "General Support")


def urgency_for(intent: str, text: str, sentiment: float) -> str:
    if re.search(r"stolen|compromised|not_recognised|swallowed|lost", intent) or re.search(
            r"(?i)fraud|hack|stole|urgent|unauthori", text):
        return "HIGH"
    if sentiment < -0.4 or re.search(r"declined|failed|not_working|pending|charged_twice", intent):
        return "MEDIUM"
    return "NORMAL"


def extract_entities(text: str):
    return [(kind, match) for kind, pattern in PATTERNS.items() for match in re.findall(pattern, text, re.I)]
