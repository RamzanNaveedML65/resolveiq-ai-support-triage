"""End-to-end triage of one message."""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .privacy import mask_pii
from .rules import extract_entities, team_for, urgency_for

_sentiment = SentimentIntensityAnalyzer()


def triage(model, message: str) -> dict:
    if not message or not message.strip():
        raise ValueError("message is empty")
    text = mask_pii(message.strip())
    probs = model.predict_proba([text])[0]
    top = probs.argsort()[::-1][:3]
    intent = str(model.classifier.classes_[top[0]])
    confidence = float(probs[top[0]])
    score = _sentiment.polarity_scores(text)["compound"]
    return {
        "text": text,
        "intent": intent,
        "confidence": confidence,
        "top3": {str(model.classifier.classes_[i]): float(probs[i]) for i in top},
        "team": team_for(intent),
        "urgency": urgency_for(intent, text, score),
        "sentiment": "Negative" if score < -0.05 else "Positive" if score > 0.05 else "Neutral",
        "entities": extract_entities(text),
        "route": "AUTO-ROUTE" if confidence >= model.threshold else "HUMAN REVIEW",
    }
