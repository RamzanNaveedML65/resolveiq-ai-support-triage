"""Train, tune, evaluate and save the intent model."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
from sklearn.metrics import accuracy_score, f1_score

from resolveiq.config import MODEL_PATH
from resolveiq.data import load_splits
from resolveiq.model import IntentModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["minilm", "tfidf"], default="minilm")
    args = parser.parse_args()

    train, val, test = load_splits()
    model = IntentModel(args.backend).fit(train.text, train.category)
    model.tune_threshold(val.text, val.category)
    pred = model.classifier.classes_[model.predict_proba(test.text.tolist()).argmax(1)]
    metrics = {"backend": args.backend,
               "accuracy": round(accuracy_score(test.category, pred), 4),
               "macro_f1": round(f1_score(test.category, pred, average="macro"), 4),
               "threshold": round(float(model.threshold), 2)}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (MODEL_PATH.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
