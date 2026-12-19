"""Interactive Streamlit app for Handwritten Character & Word Recognition (CodeAlpha Task 3)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.config import MODELS_DIR, REPORTS_DIR, SAMPLES_DIR
from src.predict import CharacterPredictor

st.set_page_config(
    page_title="Handwritten Character Recognition — CodeAlpha",
    page_icon=":material/draw:",
    layout="wide",
)

# CCv2 interactive HTML5 drawing pad (no legacy v1 APIs)
_CANVAS_HTML = """
<div class="pad-wrap">
  <div class="pad-toolbar">
    <label class="stroke-lbl">Brush <input id="brushSize" type="range" min="10" max="32" value="18" /></label>
    <div class="btn-group">
      <button id="clearBtn" type="button" class="btn secondary">Clear</button>
      <button id="predictBtn" type="button" class="btn primary">Recognize</button>
    </div>
  </div>
  <canvas id="drawCanvas" width="480" height="240"></canvas>
</div>
"""

_CANVAS_CSS = """
.pad-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-family: var(--st-font, sans-serif);
}
.pad-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.stroke-lbl {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: var(--st-text-color, #0f172a);
}
.btn-group {
  display: flex;
  gap: 8px;
}
.btn {
  padding: 6px 14px;
  border-radius: 6px;
  border: 1px solid #cbd5e1;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.btn.secondary {
  background: #ffffff;
  color: #0f172a;
}
.btn.primary {
  background: var(--st-primary-color, #2563eb);
  border-color: var(--st-primary-color, #2563eb);
  color: #ffffff;
}
#drawCanvas {
  width: 100%;
  max-width: 480px;
  height: 240px;
  background: #ffffff;
  border: 2px solid #cbd5e1;
  border-radius: 10px;
  cursor: crosshair;
  touch-action: none;
}
"""

_CANVAS_JS = """
export default function (component) {
  const { parentElement, setTriggerValue } = component;
  const canvas = parentElement.querySelector("#drawCanvas");
  const clearBtn = parentElement.querySelector("#clearBtn");
  const predictBtn = parentElement.querySelector("#predictBtn");
  const brushInput = parentElement.querySelector("#brushSize");
  if (!canvas || !clearBtn || !predictBtn || !brushInput) return;

  const ctx = canvas.getContext("2d");
  const resetCanvas = () => {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };
  if (!canvas.dataset.initialized) {
    resetCanvas();
    canvas.dataset.initialized = "1";
  }

  let drawing = false;
  const getPos = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const onDown = (e) => {
    drawing = true;
    canvas.setPointerCapture(e.pointerId);
    const p = getPos(e);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
  };
  const onMove = (e) => {
    if (!drawing) return;
    const p = getPos(e);
    ctx.lineWidth = Number(brushInput.value);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#0f172a";
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  };
  const onUp = () => {
    drawing = false;
    ctx.closePath();
  };

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);

  clearBtn.onclick = () => resetCanvas();
  predictBtn.onclick = () => {
    setTriggerValue("image_data_url", canvas.toDataURL("image/png"));
  };

  return () => {
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
  };
}
"""

_DRAW_PAD = st.components.v2.component(
    "handwriting_draw_pad",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)


@st.cache_resource
def get_predictor() -> CharacterPredictor | None:
    if not (MODELS_DIR / "best_cnn.pt").exists():
        return None
    return CharacterPredictor(MODELS_DIR)


@st.cache_data(ttl="5m")
def load_metrics() -> dict | None:
    path = REPORTS_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data(ttl="5m")
def load_history() -> dict | None:
    path = MODELS_DIR / "history.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def decode_data_url(data_url: str) -> bytes:
    _, b64_data = data_url.split(",", 1)
    return base64.b64decode(b64_data)


def draw_word_boxes(image_bytes: bytes, chars_info: list[dict[str, object]]) -> Image.Image:
    img = Image.open(Path(image_bytes) if isinstance(image_bytes, Path) else __import__("io").BytesIO(image_bytes))
    rgb = img.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for item in chars_info:
        x1, y1, x2, y2 = item["bbox"]  # type: ignore[misc]
        draw.rectangle([x1, y1, x2, y2], outline="#2563eb", width=2)
    return rgb


st.title("Handwritten character recognition")
st.caption("CodeAlpha Machine Learning Internship — Task 3 | EMNIST Balanced (47 Classes) + PyTorch CNN")

predictor = get_predictor()
metrics = load_metrics()

if predictor is None:
    st.error(
        "Trained CNN checkpoint not found in `models/`. Run `python -m src.train` first.",
        icon=":material/error:",
    )
    st.stop()

with st.sidebar:
    st.subheader("Model summary", anchor=False)
    if metrics:
        st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        st.metric("Macro F1-score", f"{metrics['test_macro_f1'] * 100:.2f}%")
        st.caption(
            f"Dataset: **{metrics['dataset']}** · Classes: **{metrics['num_classes']}** "
            f"(`0–9`, `A–Z`, `11` lowercase)"
        )
    st.divider()
    st.markdown(
        "**Capabilities**\n"
        "- Single character classification (CNN)\n"
        "- Multi-character word segmentation\n"
        "- Interactive HTML5 drawing canvas\n"
        "- CRNN sequence extension ready (`src/model.py`)"
    )

view = st.segmented_control(
    "Workspace view",
    ["Recognize handwriting", "Model performance"],
    default="Recognize handwriting",
    label_visibility="collapsed",
)

if view == "Recognize handwriting":
    col_opts1, col_opts2 = st.columns(2)
    with col_opts1:
        input_mode = st.segmented_control(
            "Input method",
            ["Sample test images", "Draw on canvas", "Upload image"],
            default="Sample test images",
        )
    with col_opts2:
        rec_mode = st.segmented_control(
            "Recognition mode",
            ["Single character", "Multi-character word"],
            default="Single character",
        )

    image_bytes: bytes | None = None
    image_label = ""

    col_in, col_out = st.columns([1.05, 1.2], gap="large")

    with col_in:
        with st.container(border=True):
            if input_mode == "Sample test images":
                sample_files = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
                if not sample_files:
                    st.info("No sample images found in `samples/`.")
                else:
                    chosen = st.selectbox("Select held-out test image", [f.name for f in sample_files])
                    chosen_path = SAMPLES_DIR / chosen
                    image_bytes = chosen_path.read_bytes()
                    image_label = chosen
                    st.image(image_bytes, caption=f"Input: {chosen}", width=260)

            elif input_mode == "Draw on canvas":
                st.caption("Draw a digit (`0–9`), letter (`A–Z`), or short word, then click **Recognize**.")
                pad_res = _DRAW_PAD(
                    key="handwriting_pad",
                    on_image_data_url_change=lambda: None,
                )
                if pad_res.image_data_url:
                    st.session_state["last_canvas_png"] = decode_data_url(pad_res.image_data_url)
                if "last_canvas_png" in st.session_state:
                    image_bytes = st.session_state["last_canvas_png"]
                    image_label = "canvas_drawing.png"

            else:
                uploaded = st.file_uploader("Upload a handwritten character or word image", type=["png", "jpg", "jpeg"])
                if uploaded is not None:
                    image_bytes = uploaded.read()
                    image_label = uploaded.name
                    st.image(image_bytes, caption=uploaded.name, width=260)

    with col_out:
        if image_bytes is None:
            with st.container(border=True):
                st.info("Provide or draw an image on the left to run CNN inference.", icon=":material/info:")
        elif rec_mode == "Single character":
            res = predictor.predict_character(image_bytes, top_k=5)
            with st.container(horizontal=True):
                with st.container(border=True):
                    st.metric("Predicted character", f"'{res['character']}'")
                with st.container(border=True):
                    st.metric("Confidence", f"{res['confidence'] * 100:.2f}%")

            with st.container(border=True):
                st.subheader("Top-5 probabilities & normalized 28×28 input", anchor=False)
                c_chart, c_prev = st.columns([1.6, 1])
                with c_chart:
                    top_df = pd.DataFrame(
                        [
                            {
                                "Character": f"'{item['character']}'",
                                "Probability": round(float(item["confidence"]) * 100, 2),
                            }
                            for item in res["top_k"]  # type: ignore[attr-defined]
                        ]
                    )
                    bar = (
                        alt.Chart(top_df)
                        .mark_bar(cornerRadiusEnd=4, color="#2563eb")
                        .encode(
                            x=alt.X("Probability:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
                            y=alt.Y("Character:N", sort="-x", title=None),
                            tooltip=["Character", "Probability"],
                        )
                        .properties(height=210)
                    )
                    st.altair_chart(bar)
                with c_prev:
                    preview = (res["processed_image"] * 255.0).astype(np.uint8)  # type: ignore[operator]
                    st.image(preview, caption="28×28 centered tensor", width=150)

        else:
            res = predictor.predict_word(image_bytes)
            chars_info: list[dict[str, object]] = res["characters"]  # type: ignore[assignment]
            with st.container(border=True):
                st.metric("Predicted sequence", res["word"] or "(No characters detected)")
            if chars_info:
                with st.container(border=True):
                    st.subheader("Segmented characters", anchor=False)
                    boxed = draw_word_boxes(image_bytes, chars_info)
                    st.image(boxed, caption=f"Detected {len(chars_info)} character(s) in {image_label}", width="stretch")
                    char_df = pd.DataFrame(
                        [
                            {
                                "Position": idx,
                                "Character": item["character"],
                                "Confidence (%)": round(float(item["confidence"]) * 100, 2),
                            }
                            for idx, item in enumerate(chars_info, start=1)
                        ]
                    )
                    st.dataframe(char_df, hide_index=True)

else:
    if metrics is None:
        st.info("Training metrics not available yet.")
    else:
        with st.container(horizontal=True):
            with st.container(border=True):
                st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Best validation accuracy", f"{metrics['best_val_accuracy'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Macro F1-score", f"{metrics['test_macro_f1'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Test samples", f"{metrics['test_samples']:,}")

        history = load_history()
        if history:
            with st.container(border=True):
                st.subheader("Training history", anchor=False)
                hist_df = pd.DataFrame(
                    {
                        "Epoch": list(range(1, len(history["train_acc"]) + 1)),
                        "Train accuracy": [round(v * 100, 2) for v in history["train_acc"]],
                        "Validation accuracy": [round(v * 100, 2) for v in history["val_acc"]],
                    }
                ).melt(id_vars="Epoch", var_name="Split", value_name="Accuracy (%)")
                chart = (
                    alt.Chart(hist_df)
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x="Epoch:Q",
                        y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[40, 100])),
                        color="Split:N",
                        tooltip=["Epoch", "Split", "Accuracy (%)"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart)

        col1, col2 = st.columns(2)
        curves_path = REPORTS_DIR / "training_curves.png"
        cm_path = REPORTS_DIR / "confusion_matrix.png"
        if curves_path.exists():
            with col1:
                with st.container(border=True):
                    st.subheader("Loss & accuracy curves", anchor=False)
                    st.image(str(curves_path), width="stretch")
        if cm_path.exists():
            with col2:
                with st.container(border=True):
                    st.subheader("Normalized confusion matrix", anchor=False)
                    st.image(str(cm_path), width="stretch")
