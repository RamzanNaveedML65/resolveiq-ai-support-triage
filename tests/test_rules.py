import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from resolveiq.privacy import mask_pii
from resolveiq.rules import extract_entities, team_for, urgency_for


def test_card_and_email_are_masked():
    out = mask_pii("Card 4111 1111 1111 1111, mail ali@example.com")
    assert "4111" not in out and "[CARD]" in out and "[EMAIL]" in out


def test_topping_is_not_pin():
    assert team_for("topping_up_by_card") == "Payments & Transfers"
    assert team_for("change_pin") == "Fraud & Security"


def test_stolen_card_is_high_urgency():
    assert urgency_for("lost_or_stolen_card", "help", 0.0) == "HIGH"


def test_entities():
    found = dict(extract_entities("card ending 4417 charged £250 yesterday"))
    assert found == {"Amount": "£250", "Date": "yesterday", "Card (last 4)": "4417"}
