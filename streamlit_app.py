import os
import json
import html
import base64
import tempfile
import uuid
from io import BytesIO
from datetime import datetime
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as ReportImage,
    Table, TableStyle
)

# ============================================================
# 1. PAGE, PATHS AND CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CholestoAI | Otoscopic Image Research",
    page_icon="🩺",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(ROOT / "model" / "model.keras")))
CONFIG_PATH = ROOT / "model_config.json"

DEFAULT_CONFIG = {
    "class_names": [
        "Central Perforation",
        "Cholesteatoma",
        "Normal Tympanic Membrane",
    ],
    "input_size": [224, 224],
    "preprocessing": "mobilenet_v2_internal",
    "gradcam_layer": "gradcam_features",
}

try:
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            CONFIG = {**DEFAULT_CONFIG, **json.load(f)}
    else:
        CONFIG = DEFAULT_CONFIG.copy()

    CLASS_NAMES = CONFIG["class_names"]
    INPUT_SIZE = tuple(CONFIG["input_size"])
    PREPROCESSING = CONFIG["preprocessing"]
    if len(CLASS_NAMES) != 3:
        raise ValueError("model_config.json must contain exactly three class_names.")
    if len(INPUT_SIZE) != 2:
        raise ValueError("input_size must contain [height, width].")
except Exception as exc:
    CONFIG = DEFAULT_CONFIG.copy()
    CLASS_NAMES = CONFIG["class_names"]
    INPUT_SIZE = tuple(CONFIG["input_size"])
    PREPROCESSING = CONFIG["preprocessing"]
    CONFIG_ERROR = f"{type(exc).__name__}: {exc}"
else:
    CONFIG_ERROR = None


# ============================================================
# 2. LOAD THE TRAINED MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading the trained CholestoAI model...")
def load_model_safely(model_path_string):
    path = Path(model_path_string)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found at {path}. Upload model.keras into the model/ folder."
        )
    model = tf.keras.models.load_model(str(path), compile=False)
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError("This application expects a single model output.")
    output_units = int(output_shape[-1])
    if output_units != len(CLASS_NAMES):
        raise ValueError(
            f"The model returns {output_units} outputs, but model_config.json "
            f"contains {len(CLASS_NAMES)} class names. Check class order."
        )
    return model


MODEL = None
MODEL_ERROR = CONFIG_ERROR
if MODEL_ERROR is None:
    try:
        MODEL = load_model_safely(str(MODEL_PATH))
    except Exception as exc:
        MODEL_ERROR = f"{type(exc).__name__}: {exc}"


# ============================================================
# 3. IMAGE PREPROCESSING AND PREDICTION
# ============================================================

def preprocess_image(image: Image.Image) -> np.ndarray:
    if image is None:
        raise ValueError("No image was supplied.")

    image = image.convert("RGB").resize(
        (INPUT_SIZE[1], INPUT_SIZE[0]),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32)

    if PREPROCESSING in ("zero_to_255", "mobilenet_v2_internal"):
        pass
    elif PREPROCESSING == "zero_to_one":
        array = array / 255.0
    elif PREPROCESSING == "mobilenet_v2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    else:
        raise ValueError(
            f"Unsupported preprocessing setting: {PREPROCESSING}. "
            "Use zero_to_255, zero_to_one, or mobilenet_v2."
        )
    return np.expand_dims(array, axis=0)


def predict_scores(model, image_batch: np.ndarray) -> np.ndarray:
    prediction = model.predict(image_batch, verbose=0)
    raw_scores = np.asarray(prediction, dtype=np.float64)

    if raw_scores.ndim != 2 or raw_scores.shape[0] != 1:
        raise ValueError(f"Unexpected model output shape: {raw_scores.shape}.")
    raw_scores = raw_scores[0]

    if len(raw_scores) != len(CLASS_NAMES):
        raise ValueError("Model output count does not match configured class names.")
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("The model returned non-finite values.")

    # Keep outputs that already form a probability distribution; otherwise softmax logits.
    if (
        np.all(raw_scores >= 0)
        and np.all(raw_scores <= 1)
        and np.isclose(np.sum(raw_scores), 1.0, atol=1e-3)
    ):
        scores = raw_scores / np.sum(raw_scores)
    else:
        shifted = raw_scores - np.max(raw_scores)
        exponentials = np.exp(shifted)
        scores = exponentials / np.sum(exponentials)

    return scores.astype(np.float32)


# ============================================================
# 4. GRAD-CAM EXPLANATION
# ============================================================

def make_gradcam(model, image_batch: np.ndarray, class_index: int) -> Image.Image:
    """Grad-CAM using the explicitly named feature layer in the trained model."""
    try:
        target_layer_name = CONFIG.get("gradcam_layer", "gradcam_features")
        target_layer = model.get_layer(target_layer_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
            name="cholestoai_gradcam_model",
        )

        image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)
        if image_tensor.shape.rank == 3:
            image_tensor = tf.expand_dims(image_tensor, axis=0)
        if image_tensor.shape.rank != 4:
            raise ValueError(f"Expected rank-4 image batch; got {image_tensor.shape}.")

        with tf.GradientTape() as tape:
            feature_maps, predictions = grad_model(image_tensor, training=False)
            class_score = predictions[:, int(class_index)]

        gradients = tape.gradient(class_score, feature_maps)
        if gradients is None:
            raise RuntimeError("Gradients are disconnected from the gradcam_features layer.")

        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.reduce_sum(feature_maps[0] * weights[0][tf.newaxis, tf.newaxis, :], axis=-1)
        cam = tf.nn.relu(cam)
        peak = tf.reduce_max(cam)
        peak_value = float(peak.numpy())
        if not np.isfinite(peak_value) or peak_value <= 0:
            raise RuntimeError("Grad-CAM returned an empty heatmap.")

        cam = (cam / (peak + tf.keras.backend.epsilon())).numpy()
        cam = np.clip(cam, 0.0, 1.0)
        cam_image = Image.fromarray(np.uint8(cam * 255)).resize(
            (INPUT_SIZE[1], INPUT_SIZE[0]), Image.Resampling.BILINEAR
        )
        heat = np.asarray(cam_image, dtype=np.float32) / 255.0
        colored = cm.jet(heat)[..., :3]
        colored = np.uint8(np.clip(colored, 0.0, 1.0) * 255)
        return Image.fromarray(colored, mode="RGB")

    except Exception as exc:
        raise RuntimeError(
            f"Grad-CAM failed using layer '{CONFIG.get('gradcam_layer', 'gradcam_features')}': "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def make_overlay(original: Image.Image, heatmap: Image.Image) -> Image.Image:
    base = original.convert("RGB").resize(heatmap.size)
    return Image.blend(base, heatmap.convert("RGB"), alpha=0.38)


# ============================================================
# 5. REPORT HELPERS
# ============================================================

def image_data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def safe_text(value: str) -> str:
    return html.escape(str(value or "").strip())


def build_html_report(
    report_id, timestamp, study_id, predicted_class, highest_score,
    score_rows, margin, original, heatmap, overlay, gradcam_note
):
    score_table = "".join(
        f"<tr><td>{safe_text(name)}</td><td>{value:.2f}%</td></tr>"
        for name, value in score_rows
    )
    original_uri = image_data_uri(original)
    heat_uri = image_data_uri(heatmap)
    overlay_uri = image_data_uri(overlay)
    study = safe_text(study_id) if study_id.strip() else "Not provided"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CholestoAI Research Assessment</title>
<style>
*{{box-sizing:border-box}}
body{{font-family:Arial,sans-serif;color:#172033;margin:0;background:#f2f5f9}}
.page{{max-width:1050px;margin:28px auto;background:white;padding:34px;border-radius:16px}}
h1{{margin:0;color:#12304a}}
.sub{{color:#64748b;margin-top:8px}}
.pill{{display:inline-block;background:#e8f2fb;color:#15517a;padding:7px 12px;border-radius:30px;font-size:12px;font-weight:bold;margin:0 0 18px}}
.result{{background:#f1f7fb;padding:20px;border-radius:12px;margin:18px 0}}
.score{{font-size:30px;font-weight:bold;color:#12577b}}
table{{border-collapse:collapse;width:100%;margin-top:12px}}
td,th{{padding:11px;border-bottom:1px solid #e5eaf0;text-align:left}}
.images{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:20px 0}}
.images img{{width:100%;border-radius:8px;border:1px solid #dce3eb}}
.caption{{font-size:13px;color:#526174;margin:6px 0}}
.notice{{background:#fff8e8;border-left:4px solid #d89b24;padding:14px;margin-top:22px;line-height:1.5}}
button{{background:#15577a;color:white;border:0;border-radius:8px;padding:12px 18px;font-weight:bold;cursor:pointer}}
@media print{{body{{background:white}}.page{{box-shadow:none;margin:0;max-width:none}}.no-print{{display:none}}}}
@media(max-width:700px){{.images{{grid-template-columns:1fr}}.page{{margin:0;padding:20px}}}}
</style>
</head>
<body>
<main class="page">
<div class="pill">RESEARCH PROTOTYPE · AI-ASSISTED IMAGE ANALYSIS</div>
<h1>CholestoAI</h1>
<div class="sub">Otoscopic Image Classification Research Report</div>
<p><b>Report ID:</b> {safe_text(report_id)}<br>
<b>Generated:</b> {safe_text(timestamp)}<br>
<b>Study / Case ID:</b> {study}</p>
<section class="result">
<h2>Model's highest-scoring class: {safe_text(predicted_class)}</h2>
<div class="score">{highest_score:.2f}% model score</div>
<p>This is the model's highest class score. It is not a clinically calibrated probability and is not a confirmed diagnosis.</p>
</section>
<h3>Class score distribution</h3>
<table><thead><tr><th>Model class</th><th>Model score</th></tr></thead>
<tbody>{score_table}</tbody></table>
<h3>Prediction separation</h3>
<p>Difference between the highest and second-highest class scores: <b>{margin:.2f} percentage points</b>.</p>
<h3>Image explanation (Grad-CAM)</h3>
<div class="images">
<div><img src="{original_uri}"><div class="caption">Original otoscopic image</div></div>
<div><img src="{heat_uri}"><div class="caption">Grad-CAM heatmap</div></div>
<div><img src="{overlay_uri}"><div class="caption">Grad-CAM overlay</div></div>
</div>
<p>{safe_text(gradcam_note)}</p>
<div class="notice">
<b>Research-use limitation:</b> CholestoAI is an experimental research prototype and is not a clinically validated diagnostic device. Model scores are not clinically calibrated probabilities. Grad-CAM is an explanation aid, not lesion segmentation or proof of disease. This report must not be used to make treatment decisions. Clinical assessment by a qualified ENT professional is required.
</div>
<p class="caption">Only upload patient images when you have the required consent and authorization. Avoid entering patient names or other direct identifiers.</p>
<div class="no-print"><button onclick="window.print()">Print this report</button></div>
</main></body></html>"""


def create_pdf_report(
    pdf_path, report_id, timestamp, study_id, predicted_class, highest_score,
    score_rows, margin, original, heatmap, overlay, gradcam_note
):
    temp_dir = Path(tempfile.mkdtemp(prefix="cholestoai_report_"))
    original_path = temp_dir / "original.jpg"
    heatmap_path = temp_dir / "heatmap.jpg"
    overlay_path = temp_dir / "overlay.jpg"
    original.save(original_path, quality=90)
    heatmap.save(heatmap_path, quality=90)
    overlay.save(overlay_path, quality=90)

    document = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CholestoTitle", parent=styles["Title"],
        textColor=colors.HexColor("#12304a"), alignment=TA_LEFT,
        fontSize=22, leading=27,
    ))
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"],
        fontSize=8.5, leading=12, textColor=colors.HexColor("#536273"),
    ))
    study = safe_text(study_id) if study_id.strip() else "Not provided"
    story = [
        Paragraph("CholestoAI", styles["CholestoTitle"]),
        Paragraph("Otoscopic Image Classification Research Report", styles["Heading2"]),
        Spacer(1, 5 * mm),
        Paragraph(
            f"<b>Report ID:</b> {safe_text(report_id)}<br/>"
            f"<b>Generated:</b> {safe_text(timestamp)}<br/>"
            f"<b>Study / Case ID:</b> {study}", styles["BodyText"]
        ),
        Spacer(1, 5 * mm),
        Paragraph("Model's highest-scoring class: " + safe_text(predicted_class), styles["Heading2"]),
        Paragraph(f"Highest model score: <b>{highest_score:.2f}%</b>", styles["BodyText"]),
        Paragraph(
            "This is a model score, not a clinically calibrated probability or confirmed diagnosis.",
            styles["SmallNote"]
        ),
        Paragraph(
            f"Difference from second-highest score: <b>{margin:.2f} percentage points</b>.",
            styles["BodyText"]
        ),
        Spacer(1, 4 * mm),
        Paragraph("Class score distribution", styles["Heading3"]),
    ]
    table_data = [["Model class", "Model score"]]
    table_data.extend([[name, f"{value:.2f}%"] for name, value in score_rows])
    score_table = Table(table_data, colWidths=[105 * mm, 45 * mm])
    score_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f2f8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#12304a")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d7e0e8")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    story.extend([score_table, Spacer(1, 6 * mm),
                  Paragraph("Image explanation (Grad-CAM)", styles["Heading2"])])
    image_width = 52 * mm
    image_height = image_width * 0.78
    image_data = [
        [
            ReportImage(str(original_path), width=image_width, height=image_height),
            ReportImage(str(heatmap_path), width=image_width, height=image_height),
            ReportImage(str(overlay_path), width=image_width, height=image_height),
        ],
        [
            Paragraph("Original image", styles["SmallNote"]),
            Paragraph("Grad-CAM heatmap", styles["SmallNote"]),
            Paragraph("Grad-CAM overlay", styles["SmallNote"]),
        ],
    ]
    image_table = Table(image_data, colWidths=[55 * mm, 55 * mm, 55 * mm])
    image_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.extend([
        image_table, Spacer(1, 6 * mm),
        Paragraph("Grad-CAM note", styles["Heading3"]),
        Paragraph(safe_text(gradcam_note), styles["BodyText"]),
        Spacer(1, 5 * mm),
        Paragraph("Important research-use limitation", styles["Heading3"]),
        Paragraph(
            "This application is an experimental research prototype and has not been "
            "established as a clinically validated diagnostic device. Model scores are "
            "not clinically calibrated probabilities. Grad-CAM is an explanation aid, "
            "not lesion segmentation or proof of disease. Do not use this report to make "
            "treatment decisions. Clinical assessment by a qualified ENT professional is required.",
            styles["BodyText"]
        ),
        Spacer(1, 3 * mm),
        Paragraph(
            "Only upload patient images when you have appropriate consent and authorization. "
            "Avoid entering patient names or direct identifiers.",
            styles["SmallNote"]
        ),
    ])
    document.build(story)


# ============================================================
# 6. ANALYSIS PIPELINE
# ============================================================

def analyze_image(image: Image.Image, study_id: str):
    if MODEL is None:
        raise RuntimeError(MODEL_ERROR or "The trained model is unavailable.")

    original = image.convert("RGB")
    resized_original = original.resize(
        (INPUT_SIZE[1], INPUT_SIZE[0]), Image.Resampling.BILINEAR
    )
    image_batch = preprocess_image(original)
    scores = predict_scores(MODEL, image_batch)

    sorted_indices = np.argsort(scores)[::-1]
    top_index = int(sorted_indices[0])
    second_index = int(sorted_indices[1])
    predicted_class = CLASS_NAMES[top_index]
    highest_score = float(scores[top_index] * 100)
    second_score = float(scores[second_index] * 100)
    margin = highest_score - second_score
    score_rows = [(CLASS_NAMES[i], float(scores[i] * 100)) for i in range(len(CLASS_NAMES))]

    try:
        heatmap = make_gradcam(MODEL, image_batch, top_index)
        overlay = make_overlay(resized_original, heatmap)
        gradcam_note = (
            "Grad-CAM was generated from an intermediate convolutional feature map. "
            "Highlighting is an explanation aid only; it is not a lesion boundary "
            "or anatomical localization."
        )
    except Exception as exc:
        heatmap = Image.new("RGB", (INPUT_SIZE[1], INPUT_SIZE[0]), color=(235, 238, 242))
        overlay = resized_original.copy()
        gradcam_note = (
            "Grad-CAM was unavailable for this model configuration. Prediction was "
            f"still completed. Technical detail: {exc}"
        )

    report_id = "CAI-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5].upper()
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    output_dir = Path(tempfile.mkdtemp(prefix="cholestoai_report_"))
    pdf_path = output_dir / f"{report_id}.pdf"
    html_path = output_dir / f"{report_id}_printable.html"

    create_pdf_report(
        pdf_path, report_id, timestamp, study_id or "", predicted_class,
        highest_score, score_rows, margin, resized_original, heatmap, overlay, gradcam_note
    )
    html_document = build_html_report(
        report_id, timestamp, study_id or "", predicted_class, highest_score,
        score_rows, margin, resized_original, heatmap, overlay, gradcam_note
    )
    html_path.write_text(html_document, encoding="utf-8")

    return {
        "report_id": report_id,
        "timestamp": timestamp,
        "predicted_class": predicted_class,
        "highest_score": highest_score,
        "margin": margin,
        "score_rows": score_rows,
        "original": resized_original,
        "heatmap": heatmap,
        "overlay": overlay,
        "gradcam_note": gradcam_note,
        "pdf_path": pdf_path,
        "html_path": html_path,
    }


# ============================================================
# 7. STREAMLIT USER INTERFACE
# ============================================================

st.markdown(
    """
    <style>
    .block-container {max-width: 1250px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {background: linear-gradient(120deg,#102d46,#1c5874); color:white;
           padding:28px 32px; border-radius:16px; margin-bottom:20px;}
    .hero h1 {color:white; margin:6px 0;}
    .hero p {color:#e5f1f8; margin-bottom:0;}
    .notice {background:#fff8e8; border-left:4px solid #d89b24;
             padding:14px 16px; border-radius:8px; color:#3f3420;}
    </style>
    <div class="hero">
      <div style="font-size:12px;letter-spacing:1.5px;font-weight:700;opacity:.9">
        MEDICAL AI · RESEARCH PROTOTYPE
      </div>
      <h1>CholestoAI</h1>
      <p>AI-assisted classification of otoscopic images across Cholesteatoma,
      Central Perforation and Normal Tympanic Membrane classes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if MODEL is None:
    st.error("Model setup required")
    st.code(MODEL_ERROR or "Model unavailable")
    st.info("Check that the trained file is present at model/model.keras and that model_config.json matches the training pipeline.")

st.markdown(
    '<div class="notice"><b>Research-use notice:</b> This is an experimental '
    'research prototype, not a clinically validated diagnostic device. '
    'Do not use its output to make diagnosis or treatment decisions.</div>',
    unsafe_allow_html=True,
)
st.write("")

left, right = st.columns([1, 1.15], gap="large")
with left:
    uploaded_file = st.file_uploader(
        "Upload otoscopic image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="Use an image you are authorized to process. Avoid patient names or identifiers.",
    )
    study_id = st.text_input(
        "Study / case ID (optional)",
        placeholder="Example: CASE-001 — do not enter patient names",
    )
    analyze_clicked = st.button(
        "Analyze image",
        type="primary",
        use_container_width=True,
        disabled=(MODEL is None or uploaded_file is None),
    )
    if uploaded_file is not None:
        try:
            preview = Image.open(uploaded_file).convert("RGB")
            st.image(preview, caption="Selected otoscopic image", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read the uploaded image: {exc}")

with right:
    st.subheader("Analysis results")
    if analyze_clicked:
        try:
            with st.spinner("Analyzing image and generating reports..."):
                uploaded_file.seek(0)
                input_image = Image.open(uploaded_file).convert("RGB")
                result = analyze_image(input_image, study_id.strip())
                st.session_state["cholestoai_result"] = result
        except Exception as exc:
            st.error(f"Image analysis could not be completed: {type(exc).__name__}: {exc}")

    result = st.session_state.get("cholestoai_result")
    if result:
        st.success("Analysis completed")
        st.markdown(f"**Highest-scoring class:** {result['predicted_class']}")
        st.metric("Highest model score", f"{result['highest_score']:.2f}%")
        st.caption(
            "This is a model score, not a clinically calibrated probability or confirmed diagnosis."
        )
        st.markdown("**Class score distribution**")
        for class_name, score in result["score_rows"]:
            st.write(f"{class_name}: **{score:.2f}%**")
            st.progress(min(max(score / 100.0, 0.0), 1.0))
        st.caption(
            f"Difference between the highest and second-highest scores: "
            f"{result['margin']:.2f} percentage points."
        )
        st.caption(f"Report ID: {result['report_id']} · {result['timestamp']}")

if result := st.session_state.get("cholestoai_result"):
    st.divider()
    st.subheader("Explainable AI")
    image_col1, image_col2, image_col3 = st.columns(3)
    with image_col1:
        st.image(result["original"], caption="Original image", use_container_width=True)
    with image_col2:
        st.image(result["heatmap"], caption="Grad-CAM heatmap", use_container_width=True)
    with image_col3:
        st.image(result["overlay"], caption="Grad-CAM overlay", use_container_width=True)
    st.caption(result["gradcam_note"])
    st.info(
        "Grad-CAM is an explanation aid. It is not a segmentation mask, does not outline "
        "a lesion, and does not independently establish the presence or location of disease."
    )

    st.divider()
    st.subheader("Printable reports")
    report_col1, report_col2 = st.columns(2)
    with report_col1:
        with open(result["pdf_path"], "rb") as f:
            st.download_button(
                "Download PDF report",
                data=f.read(),
                file_name=f"{result['report_id']}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    with report_col2:
        html_bytes = result["html_path"].read_bytes()
        st.download_button(
            "Download printable HTML report",
            data=html_bytes,
            file_name=f"{result['report_id']}_printable.html",
            mime="text/html",
            use_container_width=True,
        )
    st.caption("Open the downloaded HTML report in a browser and select “Print this report”.")

st.divider()
st.markdown(
    """
    **Important limitations:** CholestoAI is an experimental research prototype,
    not a clinically validated diagnostic system or substitute for examination by
    a qualified ENT clinician. Model scores are not clinically calibrated probabilities.
    Grad-CAM is an explanation aid, not proof of disease. Do not use this application
    to make diagnosis or treatment decisions. Upload patient images only with
    appropriate consent and authorization.
    """
)


# ============================================================
# 8. MODEL PERFORMANCE DASHBOARD (HELD-OUT TEST SET)
# ============================================================

import csv
import matplotlib.pyplot as plt

EVALUATION_PATH = ROOT / "evaluation_results.json"
METRICS_CSV_PATH = ROOT / "class_wise_metrics.csv"
CONFUSION_IMAGE_PATH = ROOT / "confusion_matrix.png"
TRAINING_CURVES_PATH = ROOT / "training_curves.png"

@st.cache_data
def load_evaluation_data():
    if not EVALUATION_PATH.is_file():
        return None, None
    with EVALUATION_PATH.open("r", encoding="utf-8") as f:
        evaluation = json.load(f)
    metrics = None
    if METRICS_CSV_PATH.is_file():
        import pandas as pd
        metrics = pd.read_csv(METRICS_CSV_PATH)
    return evaluation, metrics


def create_performance_pdf(evaluation, metrics):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("CholestoAI - Model Performance Report", styles["Title"]),
        Spacer(1, 5*mm),
        Paragraph("Evaluation on the held-out test set", styles["Heading2"]),
        Paragraph(f"Overall accuracy: {evaluation['accuracy']*100:.2f}%", styles["BodyText"]),
        Paragraph(f"Macro precision: {evaluation['macro_precision']*100:.2f}%", styles["BodyText"]),
        Paragraph(f"Macro recall: {evaluation['macro_recall']*100:.2f}%", styles["BodyText"]),
        Paragraph(f"Macro F1-score: {evaluation['macro_f1']*100:.2f}%", styles["BodyText"]),
        Spacer(1, 5*mm),
        Paragraph("Confusion matrix", styles["Heading2"]),
    ]
    cmatrix = evaluation.get("confusion_matrix", [])
    names = evaluation.get("class_names", CLASS_NAMES)
    table_data = [["Actual \ Predicted"] + names]
    for name, row in zip(names, cmatrix):
        table_data.append([name] + [str(v) for v in row])
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#183153")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.extend([table, Spacer(1, 5*mm), Paragraph("Class-wise one-vs-rest statistics", styles["Heading2"])])
    if metrics is not None:
        headers = ["Class", "TP", "TN", "FP", "FN", "Sensitivity", "Specificity", "PPV", "NPV", "F1-score"]
        rows = [headers]
        for _, r in metrics.iterrows():
            rows.append([str(r.get("Class", "")), str(int(r["TP"])), str(int(r["TN"])),
                         str(int(r["FP"])), str(int(r["FN"])),
                         f"{float(r['Sensitivity'])*100:.1f}%", f"{float(r['Specificity'])*100:.1f}%",
                         f"{float(r['PPV'])*100:.1f}%", f"{float(r['NPV'])*100:.1f}%",
                         f"{float(r['F1-score'])*100:.1f}%"])
        stats_table = Table(rows, repeatRows=1)
        stats_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#183153")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.35, colors.grey),
            ("FONTSIZE", (0,0), (-1,-1), 7),
            ("PADDING", (0,0), (-1,-1), 4),
        ]))
        story.append(stats_table)
    story.extend([Spacer(1, 6*mm), Paragraph(
        "Research limitation: these estimates are based on a small held-out test set and are not evidence of clinical validation. "
        "PPV and NPV depend on prevalence in the evaluated population. This tool must not be used as a standalone diagnostic system.",
        styles["BodyText"]
    )])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


evaluation, class_metrics = load_evaluation_data()
if evaluation is not None:
    st.divider()
    st.header("Model Performance Dashboard")
    st.caption("Results below describe the held-out test set used during model evaluation; they do not change when a visitor uploads a new image.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{evaluation['accuracy']*100:.2f}%")
    k2.metric("Macro precision", f"{evaluation['macro_precision']*100:.2f}%")
    k3.metric("Macro recall", f"{evaluation['macro_recall']*100:.2f}%")
    k4.metric("Macro F1-score", f"{evaluation['macro_f1']*100:.2f}%")

    dash_tab1, dash_tab2, dash_tab3 = st.tabs(["Confusion matrix", "Class-wise statistics", "Training curves"])
    with dash_tab1:
        cmatrix = np.asarray(evaluation["confusion_matrix"], dtype=int)
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(cmatrix, cmap="Blues")
        ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=20, ha="right")
        ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title("CholestoAI Confusion Matrix")
        threshold = cmatrix.max() / 2 if cmatrix.size else 0
        for i in range(cmatrix.shape[0]):
            for j in range(cmatrix.shape[1]):
                ax.text(j, i, str(cmatrix[i, j]), ha="center", va="center",
                        color="white" if cmatrix[i, j] > threshold else "#202020", fontsize=13)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with dash_tab2:
        if class_metrics is not None:
            display_metrics = class_metrics.copy()
            percent_cols = ["Sensitivity", "Specificity", "PPV", "NPV", "Precision", "Recall", "F1-score"]
            for col in percent_cols:
                if col in display_metrics.columns:
                    display_metrics[col] = display_metrics[col].map(lambda x: f"{float(x)*100:.2f}%")
            st.dataframe(display_metrics, use_container_width=True, hide_index=True)
            st.caption("TP, TN, FP and FN are calculated one-vs-rest for each class.")
        else:
            st.warning("class_wise_metrics.csv was not found.")
    with dash_tab3:
        if TRAINING_CURVES_PATH.is_file():
            st.image(str(TRAINING_CURVES_PATH), caption="Training and validation accuracy/loss")
        else:
            st.info("training_curves.png was not found in the application folder.")

    if class_metrics is not None:
        st.download_button(
            "Download class-wise metrics (CSV)",
            data=class_metrics.to_csv(index=False).encode("utf-8"),
            file_name="CholestoAI_Class_Wise_Metrics.csv",
            mime="text/csv",
        )
    st.download_button(
        "Download model performance report (PDF)",
        data=create_performance_pdf(evaluation, class_metrics),
        file_name="CholestoAI_Model_Performance_Report.pdf",
        mime="application/pdf",
    )
else:
    st.warning("Model evaluation files are missing. Add evaluation_results.json and class_wise_metrics.csv beside streamlit_app.py.")
