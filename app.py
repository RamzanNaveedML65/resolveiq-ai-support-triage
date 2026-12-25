"""ResolveIQ web application."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr
import joblib
import pandas as pd

from resolveiq.config import MODEL_PATH
from resolveiq.triage import triage

if not MODEL_PATH.exists():
    raise SystemExit("No model found. Run: python scripts/train.py")
model = joblib.load(MODEL_PATH)  # only load model files that you trained yourself


def nice(label):
    return label.replace("_", " ").capitalize()


def analyze(message):
    try:
        r = triage(model, message)
    except ValueError as error:
        raise gr.Error(str(error))
    summary = (f"## {nice(r['intent'])}\n**Team:** {r['team']} · **Urgency:** {r['urgency']} · "
               f"**Sentiment:** {r['sentiment']} · **Decision:** {r['route']}\n\n**Masked text:** {r['text']}")
    similar = [[t, nice(i), round(s, 3)] for t, i, s in model.similar(r["text"])]
    return summary, {nice(k): v for k, v in r["top3"].items()}, r["entities"] or [["none", "none"]], similar


def batch(path):
    if path is None:
        raise gr.Error("Upload a CSV file.")
    frame = pd.read_csv(path)
    if "text" not in frame.columns:
        raise gr.Error("CSV needs a 'text' column.")
    results = [triage(model, str(t)) for t in frame.text.dropna().head(500) if str(t).strip()]
    columns = ["text", "intent", "team", "urgency", "confidence", "route"]
    out = pd.DataFrame(results, columns=columns)
    return out.sort_values("urgency", key=lambda s: s.map({"HIGH": 0, "MEDIUM": 1, "NORMAL": 2}))


with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), title="ResolveIQ") as demo:
    gr.Markdown("# ResolveIQ")
    message = gr.Textbox(label="Customer message", lines=3)
    button = gr.Button("Analyze", variant="primary")
    gr.Examples(["I did not make this payment of £250 yesterday!", "Why is my transfer still pending?"], message)
    result = gr.Markdown()
    with gr.Row():
        intents = gr.Label(label="Top 3 intents")
        entities = gr.Dataframe(headers=["Entity", "Value"])
    similar = gr.Dataframe(headers=["Similar query", "Intent", "Score"], wrap=True)
    button.click(analyze, message, [result, intents, entities, similar])
    gr.Markdown("## Batch inbox")
    upload = gr.File(label="CSV with a 'text' column", type="filepath", file_types=[".csv"])
    run = gr.Button("Process inbox")
    table = gr.Dataframe(wrap=True)
    run.click(batch, upload, table)

if __name__ == "__main__":
    demo.launch()
