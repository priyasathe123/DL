from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, ImageFilter

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

MODEL_PATH = Path("models/digit_cnn.keras")

st.title("🔢 Handwritten Digit Recognition")
st.write(
    "Upload an image containing one handwritten digit (0–9). "
    "The CNN model will process the image and predict the digit."
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_digit(pil_image):
    """Convert a single handwritten digit to MNIST-like 28x28 input."""
    image = ImageOps.grayscale(pil_image)
    image = ImageOps.autocontrast(image)
    image = image.filter(ImageFilter.MedianFilter(size=3))
    arr = np.asarray(image, dtype=np.uint8)

    # Estimate background from the image border and make the digit bright.
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border)) > 127:
        arr = 255 - arr

    # Remove faint background noise.
    mask = arr > 35
    if not np.any(mask):
        raise ValueError(
            "No clear digit was detected. Upload a darker, clearer image "
            "with one digit on a plain background."
        )

    ys, xs = np.where(mask)
    cropped = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Preserve aspect ratio and fit digit inside a 20x20 box.
    crop_img = Image.fromarray(cropped)
    crop_img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), color=0)
    x_offset = (28 - crop_img.width) // 2
    y_offset = (28 - crop_img.height) // 2
    canvas.paste(crop_img, (x_offset, y_offset))

    # Center the digit by its intensity-weighted center of mass.
    canvas_arr = np.asarray(canvas, dtype=np.float32)
    total = canvas_arr.sum()
    if total > 0:
        yy, xx = np.indices(canvas_arr.shape)
        cy = (yy * canvas_arr).sum() / total
        cx = (xx * canvas_arr).sum() / total
        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))
        shifted = Image.new("L", (28, 28), color=0)
        shifted.paste(canvas, (shift_x, shift_y))
        canvas = shifted

    final_arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return final_arr.reshape(1, 28, 28, 1), canvas

if not MODEL_PATH.exists():
    st.error(
        "The trained model is missing. From the project folder, run "
        "`python train.py` and then restart the Streamlit app."
    )
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if uploaded_file is not None:
    try:
        original = Image.open(uploaded_file).convert("RGB")
        st.image(original, caption="Uploaded image", use_container_width=True)

        if st.button("Recognize Digit", type="primary", use_container_width=True):
            input_array, processed_image = preprocess_digit(original)
            probabilities = model.predict(input_array, verbose=0)[0]
            predicted_digit = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_digit]) * 100

            st.subheader("Preprocessed 28 × 28 image")
            st.image(processed_image.resize((224, 224)), caption="Model input", width=224)
            st.success(f"Predicted digit: **{predicted_digit}**")
            st.metric("Model confidence", f"{confidence:.2f}%")

            st.subheader("Probability for each digit")
            st.bar_chart({
                str(i): float(probabilities[i]) for i in range(10)
            })
            st.caption(
                "The confidence is the model's Softmax score, not a guarantee "
                "of correctness. Images that differ greatly from MNIST handwriting "
                "may be classified incorrectly."
            )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")

st.divider()
st.subheader("About the project")
st.write(
    "The model is a Convolutional Neural Network trained on the MNIST dataset. "
    "MNIST contains 28 × 28 grayscale images of handwritten digits from 0 to 9."
)
st.caption("Educational demonstration project.")
