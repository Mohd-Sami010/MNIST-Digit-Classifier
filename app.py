import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

from preprocess import to_mnist

st_canvas = None
CANVAS_IMPORT_ERROR = None
try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception as exc:
    CANVAS_IMPORT_ERROR = exc
    HAS_CANVAS = False

st.set_page_config(page_title="MNIST Digit Classifier", page_icon="✏️")
st.title("Handwritten digit classifier")
st.caption("CNN trained on MNIST (99.26% test accuracy). Draw a digit or upload an image.")


@st.cache_resource
def load_model():
    return keras.models.load_model("cnn_model.keras")


model = load_model()


def classify(gray):
    x = to_mnist(gray)
    if x is None:
        return None
    probs = model.predict(x.reshape(1, 28, 28, 1), verbose=0)[0]
    pred = int(np.argmax(probs))
    return x, probs, pred


def predict_and_show(gray):
    result = classify(gray)
    if result is None:
        st.info("Nothing to classify yet. Draw a digit or upload an image.")
        return
    x, probs, pred = result
    col1, col2 = st.columns(2)
    col1.image(x, caption="What the model sees (28x28)", width=150)
    col2.metric("Prediction", pred, f"{probs[pred] * 100:.1f}% confident")
    st.bar_chart(probs)


tab_draw, tab_upload = st.tabs(["Draw", "Upload image"])

with tab_draw:
    if HAS_CANVAS and st_canvas is not None:
        canvas_col, prediction_col = st.columns([1, 1], gap="large")
        with canvas_col:
            try:
                result = st_canvas(
                    stroke_width=18,
                    stroke_color="#FFFFFF",
                    background_color="#000000",
                    height=280,
                    width=280,
                    drawing_mode="freedraw",
                    return_image_data=True,
                    key="canvas",
                )
            except Exception as exc:
                st.error(f"Drawing canvas failed to load: {type(exc).__name__}: {exc}")
                result = None
        with prediction_col:
            st.markdown("### Prediction")
            prediction_slot = st.empty()
            confidence_slot = st.empty()
            prediction_slot.markdown(
                '<div style="font-size:7rem;font-weight:700;line-height:1;">—</div>',
                unsafe_allow_html=True,
            )
            confidence_slot.markdown("Draw a digit to see confidence.")
        if result is not None:
            try:
                if result.image_data is not None:
                    image_data = np.asarray(result.image_data)
                    if image_data.ndim != 3 or image_data.shape[2] < 3:
                        raise ValueError(f"Unexpected canvas image shape: {image_data.shape}")
                    gray = image_data[:, :, :3].mean(axis=2)
                    classified = classify(gray)
                    if classified is None:
                        prediction_slot.markdown(
                            '<div style="font-size:7rem;font-weight:700;line-height:1;">—</div>',
                            unsafe_allow_html=True,
                        )
                        confidence_slot.markdown("Draw a digit to see confidence.")
                    else:
                        x, probs, pred = classified
                        prediction_slot.markdown(
                            f'<div style="font-size:7rem;font-weight:700;line-height:1;">{pred}</div>',
                            unsafe_allow_html=True,
                        )
                        confidence_slot.markdown(
                            f'<div style="font-size:1.25rem;">Confidence: {probs[pred] * 100:.1f}%</div>',
                            unsafe_allow_html=True,
                        )
                        st.image(x, caption="What the model sees (28x28)", width=150)
                        st.bar_chart(probs)
            except Exception as exc:
                st.error(f"Drawing canvas processing failed: {type(exc).__name__}: {exc}")
    else:
        detail = f" ({type(CANVAS_IMPORT_ERROR).__name__}: {CANVAS_IMPORT_ERROR})" if CANVAS_IMPORT_ERROR else ""
        st.warning(f"Drawing canvas not installed.{detail} Run `pip install streamlit-drawable-canvas`, or use the Upload tab.")

with tab_upload:
    st.write("Upload a photo or screenshot of a single digit (any background).")
    file = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
    if file is not None:
        img = Image.open(file).convert("L")
        predict_and_show(np.array(img))