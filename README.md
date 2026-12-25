<div align="center">

# ResolveIQ
### AI Customer Support Triage for Fintech

*Reads a banking customer's message, predicts what they need, and decides who should handle it.*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-UI-FF7C00)
![License](https://img.shields.io/badge/License-MIT-green)

**92.8% test accuracy · 77 intents · 6 models compared**

</div>

---

## ✨ Features

| | Feature | What it does |
|---|---|---|
| 🎯 | Intent classification | 77 banking intents |
| 🚨 | Urgency detection | Flags risky cases such as stolen cards |
| 🧭 | Team routing | Sends each ticket to the right queue |
| 🙋 | Human in the loop | Low-confidence cases go to a person |
| 🔒 | PII masking | Hides card numbers, emails and phones |
| 🔎 | Semantic search | Finds similar past queries |
| 📥 | Batch inbox | Prioritises a whole CSV |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Customer message] --> B[PII masking]
    B --> C[Intent model]
    B --> D[Sentiment and entities]
    B --> E[Similar cases]
    C --> F{Confident?}
    F -->|Yes| G[Auto-route]
    F -->|No| H[Human review]
    D --> G
```

## 📊 Results (BANKING77 test set, 3,080 queries)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **MiniLM + Logistic Regression** | **92.8%** | see notebook |
| Logistic Regression (TF-IDF) | 90.36% | 90.34% |
| Linear SVM (TF-IDF) | 89.84% | 89.85% |
| Naive Bayes (TF-IDF) | 87.53% | 87.40% |

BiLSTM and fine-tuned DistilBERT are also implemented in the [notebook](notebooks/). Exact scores can vary with library versions and hardware.

<p align="center"><img src="assets/model_accuracy.png" width="80%" alt="Accuracy by model"></p>

<details><summary><b>More charts</b></summary>

![Precision, recall, F1](assets/classical_metrics.png)
![Query length](assets/query_length.png)
![Class balance](assets/class_balance.png)
![Linear SVM intents per F1 band](assets/f1_bands.png)
</details>

## 🚀 Quick start

```bash
git clone https://github.com/YOUR_USERNAME/resolveiq-ai-support-triage.git
cd resolveiq-ai-support-triage
pip install -r requirements.txt
python scripts/train.py          # downloads data, trains, saves the model
python app.py                    # opens the web app
```

No GPU is needed for the app. For all six models, open the notebook in Google Colab with a T4 GPU.

## 📁 Project structure

```
├── app.py                 # Web application
├── src/resolveiq/         # Data, model, rules, privacy, triage
├── scripts/train.py       # Training pipeline
├── notebooks/             # Full six-model experiment
├── data/sample/           # Fictional test tickets
├── docs/                  # Architecture, model card, data, usage
├── tests/                 # Unit tests
└── .github/               # CI and templates
```

The packaged app is a lightweight version of the notebook's champion pipeline. The notebook holds the richer dashboard.

## ⚠️ Limitations
English banking queries only, one intent per message, rule-based urgency that has not been formally evaluated, and no out-of-scope detection. This is a demo, not a production system. See the [model card](docs/MODEL_CARD.md).

## 📚 Data
[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0. Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*.

## 👤 Author
**Ramzan Naveed**, AI/ML Engineer · NLP course project (AI324)

⭐ If this helped you, consider starring the repo.
