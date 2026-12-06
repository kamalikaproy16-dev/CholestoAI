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
    "last_conv_layer": "gradcam_features",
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
    """Resize RGB input; MobileNetV2 preprocessing is embedded in the saved model."""
    if image is None:
        raise ValueError("No image was supplied.")

    image = image.convert("RGB").resize(
        (INPUT_SIZE[1], INPUT_SIZE[0]),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32)

    if PREPROCESSING in ("mobilenet_v2_internal", "zero_to_255"):
        # The model itself contains the preprocessing layer. Keep pixels in 0..255.
        pass
    elif PREPROCESSING == "zero_to_one":
        array = array / 255.0
    elif PREPROCESSING == "mobilenet_v2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    else:
        raise ValueError(f"Unsupported preprocessing setting: {PREPROCESSING}")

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
    """Generate Grad-CAM from the explicitly named connected feature-map layer."""
    layer_name = str(CONFIG.get("gradcam_layer", "gradcam_features")).strip()
    if not layer_name:
        layer_name = "gradcam_features"

    try:
        target_layer = model.get_layer(layer_name)
    except Exception as exc:
        raise RuntimeError(
            f"The trained model does not contain the required Grad-CAM layer '{layer_name}'. "
            "Confirm that the model was trained and saved with a layer named gradcam_features."
        ) from exc

    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
            name="cholestoai_gradcam_model",
        )

        image_batch = tf.convert_to_tensor(image_batch, dtype=tf.float32)
        if image_batch.shape.rank == 3:
            image_batch = tf.expand_dims(image_batch, axis=0)
        if image_batch.shape.rank != 4:
            raise ValueError(f"Expected a 4-D image batch; got {image_batch.shape}.")

        with tf.GradientTape() as tape:
            feature_maps, predictions = grad_model(image_batch, training=False)
            class_index = int(class_index)
            if class_index < 0 or class_index >= int(predictions.shape[-1]):
                raise ValueError(f"Invalid class index: {class_index}")
            class_score = predictions[:, class_index]

        gradients = tape.gradient(class_score, feature_maps)
        if gradients is None:
            raise RuntimeError("Gradients are disconnected from gradcam_features.")

        weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
        feature_maps = feature_maps[0]
        heatmap = tf.reduce_sum(feature_maps * weights, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_value = tf.reduce_max(heatmap)
        heatmap = tf.where(
            max_value > 0,
            heatmap / (max_value + tf.keras.backend.epsilon()),
            tf.zeros_like(heatmap),
        )
        heatmap = heatmap.numpy()

        if not np.all(np.isfinite(heatmap)) or float(np.max(heatmap)) <= 0:
            raise RuntimeError("Grad-CAM returned an empty or invalid heatmap.")

        heatmap_image = Image.fromarray(
            np.uint8(np.clip(heatmap, 0, 1) * 255)
        ).resize(
            (INPUT_SIZE[1], INPUT_SIZE[0]),
            Image.Resampling.BILINEAR,
        )
        heat = np.asarray(heatmap_image, dtype=np.float32) / 255.0
        colored_heat = cm.get_cmap("jet")(heat)[..., :3]
        return Image.fromarray(np.uint8(np.clip(colored_heat, 0, 1) * 255))

    except Exception as exc:
        raise RuntimeError(
            "Grad-CAM could not be generated. "
            f"Technical detail: {type(exc).__name__}: {exc}"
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


# ============================================================
# 8. MODEL EVALUATION DASHBOARD
# ============================================================

st.divider()
st.header("Model evaluation dashboard")
st.caption(
    "These are held-out test-set evaluation results, not performance estimates for the individual uploaded image."
)

METRICS_CSV = ROOT / "class_wise_metrics.csv"
CONFUSION_IMAGE = ROOT / "confusion_matrix.png"
CURVES_IMAGE = ROOT / "training_curves.png"

if METRICS_CSV.exists():
    try:
        import csv
        with METRICS_CSV.open("r", encoding="utf-8-sig", newline="") as metric_file:
            metric_rows = list(csv.DictReader(metric_file))

        if metric_rows:
            # Macro F1 is the unweighted mean of the three class-wise F1 scores.
            f1_values = [float(row["F1-score"]) for row in metric_rows]
            macro_f1 = float(np.mean(f1_values))
            total_tp = sum(int(float(row["TP"])) for row in metric_rows)
            total_fn = sum(int(float(row["FN"])) for row in metric_rows)
            total_support = total_tp + total_fn
            accuracy = total_tp / total_support if total_support else float("nan")

            k1, k2, k3 = st.columns(3)
            k1.metric("Test accuracy*", f"{accuracy * 100:.2f}%" if np.isfinite(accuracy) else "N/A")
            k2.metric("Macro F1-score", f"{macro_f1:.3f}")
            k3.metric("Evaluated test images", str(total_support))
            st.caption(
                "*Accuracy is derived from the one-vs-rest class-wise counts in the supplied CSV. "
                "Check that the CSV contains one row per class from the same test split."
            )

            st.subheader("Class-wise diagnostic metrics")
            display_columns = [
                "Class", "Sensitivity", "Specificity", "PPV", "NPV", "Precision", "Recall", "F1-score"
            ]
            available_columns = [c for c in display_columns if c in metric_rows[0]]
            st.dataframe(
                [{
                    col: (row[col] if col == "Class" else f"{float(row[col]):.3f}")
                    for col in available_columns
                } for row in metric_rows],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("class_wise_metrics.csv is empty.")
    except Exception as exc:
        st.error(f"Could not read class_wise_metrics.csv: {exc}")
else:
    st.info("Upload class_wise_metrics.csv to the repository root to show class-wise results.")

if CONFUSION_IMAGE.exists():
    st.subheader("Confusion matrix")
    st.image(str(CONFUSION_IMAGE), use_container_width=True)
else:
    st.info("confusion_matrix.png was not found in the repository root.")

if CURVES_IMAGE.exists():
    st.subheader("Training and validation curves")
    st.image(str(CURVES_IMAGE), use_container_width=True)
else:
    st.info("training_curves.png was not found in the repository root.")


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
