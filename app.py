import joblib
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image

st.title("MNIST Digit Recognizer")
st.write("Draw a digit (0–9) in the box below and the model will guess what it is!")

@st.cache_resource
def load_model():
    data = joblib.load("model.joblib")
    return data["model"], data["scaler"]
try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("Model not found! Run `python train_model.py` first.")
    st.stop()

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=18,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key=f"canvas_{st.session_state.canvas_key}",
)

if st.button("Prediktera"):
    if canvas_result.image_data is None:
        st.warning("Draw a digit first!")
    else:
        #konverterar ritytans rådata till en PIL-bild
        img = Image.fromarray(canvas_result.image_data.astype("uint8"))
        #konverterar den från RGBA (färg) till gråskala 
        img = img.convert("L")
        #krymper bilden till 28×28 pixlar
        img = img.resize((28, 28), Image.LANCZOS)
        # Omvandla bilden till en platt array med 784 värden (28x28) som modellen förväntar sig
        img_array = np.array(img).reshape(1, -1).astype("float32")
        # Normalisera pixelvärdena från 0-255 till 0-1
        img_scaled = scaler.transform(img_array)
        # Gör en prediktion med modellen
        prediction = model.predict(img_scaled)[0]
        # 
        #proba = model.predict_proba(img_scaled)[0]

        st.markdown(f"## Model prediction: **{prediction}**")

        #st.write("Sannolikheter per siffra:")
        #proba_dict = {str(i): float(f"{p:.2f}") for i, p in enumerate(proba)}
        #st.bar_chart(proba_dict)

if st.button("Clear"):
    st.session_state.canvas_key += 1
    st.rerun()
