# Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Paths and settings |
| `data.py` | Download and split BANKING77 |
| `privacy.py` | Mask sensitive data |
| `model.py` | Encoding, classification, threshold, similarity search |
| `rules.py` | Team, urgency, entities |
| `triage.py` | Combines all steps |
| `app.py` | User interface |

Rules are kept apart from the model so that a business can change routing without retraining.
The threshold targets 95% accuracy on validation data. This does not guarantee the same accuracy on new data.
