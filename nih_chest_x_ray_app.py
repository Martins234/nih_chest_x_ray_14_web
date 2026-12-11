import json

import os

from pathlib import Path

import numpy as np

import pandas as pd

import streamlit as st

import torch

import torch.nn as nn
import torch.nn.functional as F

from PIL import Image

from torchvision import models, transforms

# ============================================================

# MODEL CONFIGURATION

# Update these paths if your files are stored elsewhere.

# ============================================================

#CLASSIFIER_MODEL_PATH = (

    #r"C:\Users\DR. MARTINS\Desktop\nih_chest_x_ray_14_web"

    #r"\densenet121_results\densenet121_best.pt"

#)

#CLASS_NAMES_PATH = (

    #r"C:\Users\DR. MARTINS\Desktop\nih_chest_x_ray_14_web"

    #r"\densenet121_results\nih_class_names.json"

#)


# ============================================================

#Streamlit cloud deployment directory

# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "densenet121_results"

CLASSIFIER_MODEL_PATH = MODEL_DIR / "densenet121_best.pt"
CLASS_NAMES_PATH = MODEL_DIR / "nih_class_names.json"


NUM_CLASSES = 15

DEFAULT_CLASSIFICATION_THRESHOLD = 0.50

CLASSIFIER_IMAGE_SIZE = 224

FALLBACK_CLASS_NAMES = [

    "Atelectasis",

    "Cardiomegaly",

    "Consolidation",

    "Edema",

    "Effusion",

    "Emphysema",

    "Fibrosis",

    "Hernia",

    "Infiltration",

    "Mass",

    "Nodule",

    "Pleural_Thickening",

    "Pneumonia",

    "Pneumothorax",

    "No Finding",

]

# ============================================================

# PAGE AND DEVICE

# ============================================================

st.set_page_config(

    page_title="Chest X-ray Multi-label Classification",

    page_icon="🩻",

    layout="wide",

)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================

# MODEL LOADING

# ============================================================

@st.cache_resource(show_spinner="Loading classification model...")

def load_models():

    if not os.path.isfile(CLASSIFIER_MODEL_PATH):

        raise FileNotFoundError(

            f"DenseNet121 checkpoint not found:\n{CLASSIFIER_MODEL_PATH}"

        )

    # DenseNet121 classifier: 15 independent sigmoid outputs

    classifier = models.densenet121(weights=None)

    classifier.classifier = nn.Linear(

        classifier.classifier.in_features, NUM_CLASSES

    )

    try:

        checkpoint = torch.load(

            CLASSIFIER_MODEL_PATH,

            map_location=DEVICE,

            weights_only=False,

        )

    except TypeError:

        # Compatibility with PyTorch versions without weights_only.

        checkpoint = torch.load(

            CLASSIFIER_MODEL_PATH,

            map_location=DEVICE,

        )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        else:

            # Also supports a checkpoint containing only the state dictionary.

            state_dict = checkpoint

    else:

        raise ValueError("Unrecognised DenseNet121 checkpoint format.")

    # Remove DataParallel prefix if the model was saved using DataParallel.

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        new_key = key.replace("module.", "", 1) if key.startswith("module.") else key

        cleaned_state_dict[new_key] = value

    classifier.load_state_dict(cleaned_state_dict, strict=True)

    classifier.to(DEVICE)

    classifier.eval()

    return classifier

def load_class_names():

    """Read the class order used during DenseNet121 training."""

    if os.path.isfile(CLASS_NAMES_PATH):

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:

            data = json.load(file)

        if isinstance(data, list):

            names = data

        elif isinstance(data, dict):

            names = (

                data.get("class_names")

                or data.get("classes")

                or data.get("classes_names")

            )

            if names is None:

                # Supports dictionaries such as {"0": "Atelectasis", ...}.

                try:

                    names = [data[str(i)] for i in range(len(data))]

                except (KeyError, TypeError):

                    names = None

        else:

            names = None

        if names and len(names) == NUM_CLASSES:

            return [str(name) for name in names]

        st.warning(

            "Could not interpret nih_class_names.json as an ordered list of "

            "15 classes. Using the fallback class order in this application."

        )

    return FALLBACK_CLASS_NAMES

# ============================================================

# IMAGE PREPROCESSING

# Must match the DenseNet121 training normalization.

# ============================================================

classifier_transform = transforms.Compose(

    [

        transforms.Resize((CLASSIFIER_IMAGE_SIZE, CLASSIFIER_IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=[0.485, 0.456, 0.406],

            std=[0.229, 0.224, 0.225],

        ),

    ]

)

# ============================================================

# DENSENET121 MULTI-LABEL CLASSIFICATION

# ============================================================

@torch.inference_mode()

def classify_image(image, classifier):

    tensor = classifier_transform(image.convert("RGB"))

    tensor = tensor.unsqueeze(0).to(DEVICE)

    logits = classifier(tensor)

    probabilities = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    return probabilities

def generate_gradcam_plus_plus(image, classifier, target_class_index):
    """
    Generate a Grad-CAM++ heatmap for one output of the multi-label classifier.
    The target is the selected class logit (before sigmoid).
    """
    activation_store = {}

    target_layer = classifier.features.denseblock4

    def forward_hook(_module, _inputs, output):
        activation_store["features"] = output

    hook_handle = target_layer.register_forward_hook(forward_hook)

    try:
        classifier.zero_grad(set_to_none=True)

        input_tensor = classifier_transform(image.convert("RGB"))
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

        with torch.enable_grad():
            logits = classifier(input_tensor)
            activations = activation_store["features"]
            gradients = torch.autograd.grad(
                outputs=logits[0, target_class_index],
                inputs=activations,
                retain_graph=False,
                create_graph=False,
            )[0]

        # Grad-CAM++ pixel-wise weighting coefficients.
        gradients_squared = gradients.pow(2)
        gradients_cubed = gradients.pow(3)
        activation_sum = activations.sum(dim=(2, 3), keepdim=True)

        denominator = (
            2.0 * gradients_squared
            + activation_sum * gradients_cubed
            + 1e-8
        )
        alpha = gradients_squared / denominator
        positive_gradients = torch.relu(gradients)
        weights = (alpha * positive_gradients).sum(dim=(2, 3), keepdim=True)

        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0].detach().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        # Apply a JET-style colour map without requiring OpenCV.
        heatmap = np.stack(
            [
                np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0),
                np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0),
                np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0),
            ],
            axis=-1,
        )
        heatmap = (heatmap * 255).astype(np.uint8)

        original = np.asarray(image.convert("RGB"), dtype=np.float32)
        overlay = (0.60 * original + 0.40 * heatmap.astype(np.float32))
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return Image.fromarray(overlay)

    finally:
        hook_handle.remove()
        classifier.zero_grad(set_to_none=True)

# ============================================================

# FILE HELPERS

# ============================================================

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def is_supported_image(uploaded_file):

    return Path(uploaded_file.name).suffix.lower() in SUPPORTED_EXTENSIONS

def display_prediction_table(probabilities, class_names, threshold):

    df = pd.DataFrame(

        {

            "Finding": class_names,

            "Probability": probabilities,

            "Probability (%)": probabilities * 100.0,

            "Detected": probabilities >= threshold,

        }

    )

    df = df.sort_values("Probability", ascending=False).reset_index(drop=True)

    display_df = df[["Finding", "Probability (%)", "Detected"]].copy()

    display_df["Probability (%)"] = display_df["Probability (%)"].map(

        lambda value: f"{value:.2f}%"

    )

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    return df

def process_one_image(

    image,

    image_name,

    classifier,

    class_names,

    classification_threshold,

):

    st.markdown(f"### {image_name}")

    image = image.convert("RGB")

    with st.spinner("Classifying the X-ray image..."):

        probabilities = classify_image(image, classifier)

    positive_indices = np.where(probabilities >= classification_threshold)[0]

    positive_indices = sorted(

        positive_indices,

        key=lambda idx: probabilities[idx],

        reverse=True,

    )

    st.markdown("#### Multi-label classification results")

    if positive_indices:

        detected_text = ", ".join(class_names[i] for i in positive_indices)

        st.write("**Findings above threshold:**", detected_text)

    else:

        detected_text = ""

        st.info(

            "No class probability reached the selected threshold. "

            "Review the probability table below."

        )

    top_index = int(np.argmax(probabilities))

    st.markdown("#### Original image and Grad-CAM++ visualisation")
    explanation_class = st.selectbox(
        "Class to explain",
        options=list(range(len(class_names))),
        index=top_index,
        format_func=lambda idx: (
            f"{class_names[idx]} ({probabilities[idx] * 100:.2f}%)"
        ),
        key=f"gradcam_class_{image_name}",
    )

    with st.spinner("Generating Grad-CAM++ visualisation..."):
        gradcam_overlay = generate_gradcam_plus_plus(
            image=image,
            classifier=classifier,
            target_class_index=explanation_class,
        )

    image_cols = st.columns(2)
    with image_cols[0]:
        st.image(
            image,
            caption="Original chest X-ray",
            use_container_width=True,
        )
    with image_cols[1]:
        st.image(
            gradcam_overlay,
            caption=f"Grad-CAM++: {class_names[explanation_class]}",
            use_container_width=True,
        )

    metrics_cols = st.columns(3)

    with metrics_cols[0]:

        st.metric("Highest-probability class", class_names[top_index])

    with metrics_cols[1]:

        st.metric("Highest probability", f"{probabilities[top_index] * 100:.2f}%")

    with metrics_cols[2]:

        st.metric("Findings above threshold", str(len(positive_indices)))

    st.write("**Class probabilities**")

    result_df = display_prediction_table(

        probabilities, class_names, classification_threshold

    )

    # Store all findings above the selected threshold.
    detected_probabilities = {
        class_names[i]: round(float(probabilities[i] * 100), 2)
        for i in positive_indices
    }
    
    return {
        "Image": image_name,
        "Status": "Processed successfully",
        "Detected findings": detected_text,
        "Top finding": class_names[top_index],
        "Top probability (%)": round(
            float(probabilities[top_index] * 100), 2
        ),
        "Detected probabilities": detected_probabilities,
    }

# ============================================================

# STREAMLIT INTERFACE

# ============================================================

st.title("🩻 Chest X-ray Multi-label Classification")

st.write(

    "Upload chest X-ray images to pass them directly into the "

    "DenseNet121 multi-label classifier."

)

st.info(

    "This is an experimental research interface, not a medical diagnostic "

    "system. Predictions require review by a qualified clinician."

)

with st.sidebar:

    st.header("Inference settings")

    classification_threshold = st.slider(

        "Classification probability threshold",

        min_value=0.05,

        max_value=0.95,

        value=DEFAULT_CLASSIFICATION_THRESHOLD,

        step=0.05,

    )

    st.caption(f"Compute device: {DEVICE}")

try:

    classifier = load_models()

    class_names = load_class_names()

    if len(class_names) != NUM_CLASSES:

        st.error(

            f"The classifier expects {NUM_CLASSES} classes, but "

            f"{len(class_names)} class names were loaded."

        )

        st.stop()

except Exception as error:

    st.error("The model could not be loaded.")

    st.exception(error)

    st.stop()

st.subheader("Upload image(s)")

uploaded_files = st.file_uploader(

    "Upload one or multiple chest X-ray images",

    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],

    accept_multiple_files=True,

    help=(

        "Upload a single image or select multiple chest X-ray images "

        "from your computer."

    ),

)

if uploaded_files:

    valid_files = [file for file in uploaded_files if is_supported_image(file)]

    if not valid_files:

        st.warning("No supported image files were found.")

    else:

        st.write(f"Images queued: **{len(valid_files)}**")

        if st.button("Run classification", type="primary"):

            summaries = []

            progress = st.progress(0)

            status = st.empty()

            for index, uploaded_file in enumerate(valid_files):

                status.write(

                    f"Processing image {index + 1} of {len(valid_files)}: "

                    f"{uploaded_file.name}"

                )

                try:

                    uploaded_file.seek(0)

                    image = Image.open(uploaded_file).convert("RGB")

                    with st.container(border=True):

                        summary = process_one_image(

                            image=image,

                            image_name=uploaded_file.name,

                            classifier=classifier,

                            class_names=class_names,

                            classification_threshold=classification_threshold,

                        )

                        summaries.append(summary)

                except Exception as error:

                    st.error(f"Could not process {uploaded_file.name}: {error}")

                    summaries.append(

                        {

                            "Image": uploaded_file.name,

                            "Status": f"Processing error: {error}",

                            "Detected findings": "",

                            "Top finding": "",

                            "Top probability (%)": "",

                        }

                    )

                progress.progress((index + 1) / len(valid_files))

            status.success("Processing completed.")

            st.subheader("Batch summary")

            summary_df = pd.DataFrame(summaries)

            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Generate formatted TXT batch report.

            txt_lines = []
            
            txt_lines.append("=" * 75)
            txt_lines.append("CHEST X-RAY MULTI-LABEL CLASSIFICATION - BATCH RESULTS")
            txt_lines.append("=" * 75)
            txt_lines.append("")
            
            for index, row in summary_df.iterrows():
            
                txt_lines.append(f"IMAGE {index + 1}: {row['Image']}")
                txt_lines.append("-" * 75)
            
                txt_lines.append(f"Status: {row['Status']}")
            
                if row["Status"] == "Processed successfully":
            
                    txt_lines.append("")
                    txt_lines.append("DETECTED FINDINGS AND PROBABILITIES:")
            
                    detected_probabilities = row["Detected probabilities"]
            
                    if detected_probabilities:
            
                        for finding, probability in detected_probabilities.items():
            
                            txt_lines.append(
                                f"  {finding}: {probability:.2f}%"
                            )
            
                    else:
            
                        txt_lines.append(
                            "  No finding reached the selected classification threshold."
                        )
                                            
                txt_lines.append("")
                txt_lines.append("=" * 75)
                txt_lines.append("")
            
            # Convert report into downloadable TXT data.
            txt_data = "\n".join(txt_lines).encode("utf-8")
            
            st.download_button(
                "Download batch summary (TXT)",
                data=txt_data,
                file_name="chest_xray_batch_results.txt",
                mime="text/plain",
            )

else:

    st.caption("Upload an image or folder to begin.")
