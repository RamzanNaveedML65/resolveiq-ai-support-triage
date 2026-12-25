"""Intent model: a text encoder plus Logistic Regression."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from .config import ENCODER_NAME, TARGET_ACCURACY


class IntentModel:
    def __init__(self, backend: str = "minilm"):
        if backend not in ("minilm", "tfidf"):
            raise ValueError("backend must be 'minilm' or 'tfidf'")
        self.backend = backend
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.classifier = LogisticRegression(C=20 if backend == "minilm" else 10, max_iter=2000)
        self.threshold = 0.5
        self._encoder = None

    def __getstate__(self):
        return {**self.__dict__, "_encoder": None}  # do not pickle the neural encoder

    def encode(self, texts):
        if self.backend == "tfidf":
            return normalize(self.vectorizer.transform(texts))
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(ENCODER_NAME)
        return self._encoder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)

    def fit(self, texts, labels):
        texts = list(texts)
        if self.backend == "tfidf":
            self.vectorizer.fit(texts)
        self.memory = self.encode(texts)
        self.memory_texts, self.memory_labels = texts, list(labels)
        self.classifier.fit(self.memory, self.memory_labels)
        return self

    def predict_proba(self, texts):
        return self.classifier.predict_proba(self.encode(texts))

    def tune_threshold(self, texts, labels):
        """Lowest confidence that reaches the target accuracy on validation data."""
        probs = self.predict_proba(list(texts))
        conf = probs.max(1)
        hit = self.classifier.classes_[probs.argmax(1)] == np.asarray(labels)
        self.threshold = next((t for t in np.linspace(0, 0.99, 100)
                               if (conf >= t).any() and hit[conf >= t].mean() >= TARGET_ACCURACY), 0.9)
        return self.threshold

    def similar(self, text, k=5):
        scores = self.memory @ self.encode([text]).T
        scores = np.asarray(scores.todense() if hasattr(scores, "todense") else scores).ravel()
        return [(self.memory_texts[i], self.memory_labels[i], float(scores[i])) for i in scores.argsort()[::-1][:k]]
