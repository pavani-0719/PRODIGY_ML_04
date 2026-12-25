
import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib

from PIL import Image

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #101827, #192c42);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #60D5FA;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #C5D2E0;
    margin-bottom: 30px;
}

.result-card {
    background: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.15);
}

.result-name {
    font-size: 32px;
    color: #60D5FA;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "model/hand_gesture_model.keras"
    )

    class_names = np.load(
        "processed_data/class_names.npy"
    )

    return model, class_names


model, class_names = load_model()


# --------------------------------
# INITIALIZE SESSION HISTORY
# --------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction_id" not in st.session_state:
    st.session_state.last_prediction_id = None


# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">✋ Hand Gesture Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered hand gesture classification using CNN</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# MAIN LAYOUT
# --------------------------------

left, right = st.columns([1, 1])


with left:

    st.subheader("📤 Upload Gesture Image")

    uploaded_file = st.file_uploader(
        "Choose a hand gesture image",
        type=["png", "jpg", "jpeg"]
    )

    


with right:

    st.subheader("🔍 Prediction Result")

    if uploaded_file is not None:

        # Read uploaded image
        image = Image.open(uploaded_file).convert("L")

        st.image(
            image,
            caption="Uploaded Hand Gesture",
            use_container_width=True
        )

        # --------------------------------
        # IMAGE PREPROCESSING
        # --------------------------------

        resized_image = image.resize((64, 64))

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = image_array / 255.0

        image_array = image_array.reshape(
            1, 64, 64, 1
        )

        # --------------------------------
        # MODEL PREDICTION
        # --------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )

        # Get Top 3 predictions
        top_3_indices = np.argsort(
            predictions[0]
        )[-3:][::-1]

        # Get best prediction
        predicted_index = top_3_indices[0]

        predicted_class = class_names[predicted_index]

        gesture_name = predicted_class.split("_", 1)[1]

        confidence = (
            predictions[0][predicted_index] * 100
        )

        # --------------------------------
        # DISPLAY MAIN RESULT
        # --------------------------------

        st.markdown(
            f"""
            <div class="result-card">
                <p>Predicted Gesture</p>
                <div class="result-name">
                    {gesture_name.upper()}
                </div>
                <h2>{confidence:.2f}%</h2>
                <p>Prediction Confidence</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(confidence / 100))

        # --------------------------------
        # DISPLAY TOP 3 PREDICTIONS
        # --------------------------------

        st.subheader("🏆 Top 3 Predictions")

        top_3_results = []

        for index in top_3_indices:

            label = class_names[index].split(
                "_", 1
            )[1].replace("_", " ").title()

            probability = float(
                predictions[0][index]
            )

            percentage = probability * 100

            st.write(
                f"**{label}: {percentage:.2f}%**"
            )

            st.progress(probability)

            top_3_results.append({
                "Gesture": label,
                "Confidence": f"{percentage:.2f}%"
            })

        # --------------------------------
        # SAVE PREDICTION HISTORY
        # --------------------------------

        image_id = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.last_prediction_id != image_id:

            st.session_state.prediction_history.append({

                "Image": uploaded_file.name,

                "Predicted Gesture": gesture_name.title(),

                "Confidence": f"{confidence:.2f}%",

                "Top 3": top_3_results

            })

            st.session_state.last_prediction_id = image_id


# --------------------------------
# PREDICTION HISTORY
# --------------------------------

st.divider()

st.subheader("📜 Prediction History")

if st.session_state.prediction_history:

    for i, record in enumerate(
        reversed(st.session_state.prediction_history), 1
    ):

        with st.expander(
            f"{i}. {record['Image']} — {record['Predicted Gesture']}"
        ):

            st.write(
                "**Predicted Gesture:**",
                record["Predicted Gesture"]
            )

            st.write(
                "**Confidence:**",
                record["Confidence"]
            )

            st.write("**Top 3 Predictions:**")

            for result in record["Top 3"]:

                st.write(
                    f"{result['Gesture']}: {result['Confidence']}"
                )

    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history = []

        st.session_state.last_prediction_id = None

        st.rerun()

else:

    st.info(
        "No predictions yet. Upload an image to build your history!"
    )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    """
    <center>
        Developed using Python, TensorFlow, OpenCV and Streamlit
        <br>
        Hand Gesture Recognition Project
    </center>
    """,
    unsafe_allow_html=True
)
