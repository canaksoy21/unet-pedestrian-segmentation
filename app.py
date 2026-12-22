"""U-Net pedestrian segmentation - Lab 4, Deep Learning L3 (Can Aksoy, 41914)."""
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).parent
SIZE = 128                       # the network works on 128 x 128 images
METRICS = json.loads((HERE / "metrics.json").read_text())
RESULT = METRICS["results"]["mobile"]
SAMPLES = sorted(p for p in (HERE / "samples").glob("*.jpg"))

st.set_page_config(page_title="U-Net Pedestrian Segmentation", layout="wide")


@st.cache_resource
def load_model():
    return ort.InferenceSession(str(HERE / "mobile_fp16.onnx"), providers=["CPUExecutionProvider"])


def predict(image):
    """Foreground probability for every pixel, resized to the original image size."""
    x = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32)[None] / 255.0
    model = load_model()
    prob = model.run(None, {model.get_inputs()[0].name: x})[0][0, ..., 0]
    return prob, np.asarray(Image.fromarray(prob.astype(np.float32)).resize(image.size, Image.BILINEAR))


def dice_iou(truth, pred):
    inter, total = np.sum(truth & pred), truth.sum() + pred.sum()
    return (2 * inter / total, inter / (total - inter)) if total else (1.0, 1.0)


def overlay(image, mask):
    a = np.asarray(image, np.float32).copy()
    a[mask] = 0.45 * a[mask] + 0.55 * np.array([230, 40, 40])
    return Image.fromarray(a.astype(np.uint8))


def png(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


st.title("U-Net Pedestrian Segmentation")
st.write("The network marks every pixel that belongs to a pedestrian. Choose a test image or upload a street photo.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Prediction threshold", 0.05, 0.95, float(RESULT["threshold"]), 0.05,
                          help="A pixel counts as pedestrian if its probability reaches this value.")
    st.header("Test-set results")
    s = RESULT["test_tuned"]
    st.metric("Dice", f"{s['dice']:.3f}")
    st.metric("IoU", f"{s['iou']:.3f}")
    st.metric("Pixel accuracy", f"{s['accuracy']:.3f}")
    st.caption(f"{len(METRICS['split']['test'])} test images that were not used for training, threshold {RESULT['threshold']:.2f}.")

tab_try, tab_results = st.tabs(["Try the model", "Training and test results"])

with tab_try:
    source = st.radio("Image source", ["Sample test image", "Upload"], horizontal=True)
    image, truth = None, None
    if source == "Sample test image":
        names = {f"Test image {p.stem.split('_')[0]} ({p.stem.split('_', 1)[1]})": p for p in SAMPLES}
        path = names[st.selectbox("Sample", list(names))]
        image = Image.open(path).convert("RGB")
        truth = np.asarray(Image.open(path.with_name(path.stem + "_mask.png")).convert("L")) > 127
    else:
        file = st.file_uploader("JPG, PNG, BMP or WEBP", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if file:
            try:
                image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                image.thumbnail((1600, 1600))
            except (UnidentifiedImageError, OSError):
                st.error("This file could not be read as an image. Please try another one.")

    if image is not None:
        prob, prob_full = predict(image)
        mask = prob_full >= threshold
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        shown = [("Original image", image)]
        if truth is not None:
            shown.append(("Ground truth", Image.fromarray((truth * 255).astype(np.uint8))))
        shown += [("Predicted mask", mask_img), ("Overlay", overlay(image, mask))]
        for col, (title, im) in zip(st.columns(len(shown)), shown):
            col.subheader(title)
            col.image(im)
        cols = st.columns(3)
        cols[0].metric("Pedestrian pixels", f"{mask.mean() * 100:.1f}%")
        if truth is not None:
            # same definition as in the notebook: compare at 128 x 128
            t = np.asarray(Image.fromarray(truth).resize((SIZE, SIZE), Image.NEAREST))
            d, u = dice_iou(t, prob >= threshold)
            cols[1].metric("Dice of this image", f"{d:.3f}")
            cols[2].metric("IoU of this image", f"{u:.3f}")
        if not mask.any():
            st.info("No pedestrian was found at this threshold. Try a lower value.")
        st.download_button("Download the predicted mask", png(mask_img), "predicted_mask.png", "image/png")
    elif source == "Upload":
        st.info("Waiting for an image.")

with tab_results:
    st.subheader("Two models on the same test images")
    names = {"unet": "U-Net from the handout", "mobile": "U-Net with pretrained MobileNetV2 encoder (used here)"}
    st.table([{"Model": names[k], "Dice": f"{r['test_tuned']['dice']:.3f}", "IoU": f"{r['test_tuned']['iou']:.3f}",
               "Pixel accuracy": f"{r['test_tuned']['accuracy']:.3f}", "Threshold": f"{r['threshold']:.2f}",
               "Parameters": f"{r['params']:,}"} for k, r in METRICS["results"].items()])
    st.caption(f"Marking every pixel as background would already give a pixel accuracy of {METRICS['baseline_accuracy']:.3f}, "
               "so Dice and IoU are the relevant measures.")
    for f, c in [("fig_predictions.jpg", "Test images: the two best, two middle and two worst results of the improved model."),
                 ("fig_loss.png", "Training and validation loss. The dotted line marks the epoch whose weights were kept."),
                 ("fig_pairs.png", "Five image-mask pairs from the data set. Each colour is one annotated person.")]:
        st.image(str(HERE / "figures" / f), caption=c)
    st.subheader("Known limitations")
    st.markdown("- The data set has only 170 images from two campuses, so other scenes may work less well.\n"
                "- Thin parts such as feet are lost at 128 x 128 pixels.\n"
                "- People who touch are merged, because the model separates person from background and not person from person.")

st.divider()
st.caption("Data: Penn-Fudan Pedestrian Database, University of Pennsylvania. Architecture: Ronneberger, Fischer and Brox (2015). "
           "Encoder: MobileNetV2 with ImageNet weights. Can Aksoy, 41914.")
