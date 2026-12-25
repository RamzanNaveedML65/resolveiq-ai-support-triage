# Model card

- **Task:** intent classification of English banking queries (77 classes).
- **Packaged model:** all-MiniLM-L6-v2 embeddings with Logistic Regression.
- **Intended use:** education, demos, agent assistance with human oversight.
- **Not for:** automatic decisions about money, accounts or fraud.
- **Selection:** validation macro-F1; test set used for reporting.
- **Risks:** confident wrong answers on unknown topics, weaker results on other languages or writing styles, incomplete PII masking.
- **Privacy:** the training messages are stored inside the saved model for similarity search. Do not share a model trained on private data.
