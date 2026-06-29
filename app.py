# -------------------- Import Libraries --------------------

import streamlit as st
import joblib
from pathlib import Path

# -------------------- Page Configuration --------------------

st.set_page_config(
    page_title="Language Detection",
    page_icon="🌍",
    layout="centered"
)

# -------------------- Load Model --------------------

@st.cache_resource
def load_models():
    model_path = Path("models/language_model.pkl")
    tfidf_path = Path("models/tfidf.pkl")

    if not model_path.exists():
        st.error("❌ language_model.pkl not found inside models folder.")
        st.stop()

    if not tfidf_path.exists():
        st.error("❌ tfidf.pkl not found inside models folder.")
        st.stop()

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    return model, tfidf


model, tfidf = load_models()

# -------------------- Custom CSS --------------------

st.markdown("""
<style>

/* Main Container */
.block-container{
    padding-top:2rem;
}

/* Title */
.title{
    text-align:center;
    font-size:48px;
    font-weight:700;
    color:#4F8BF9;
    margin-bottom:5px;
}

/* Subtitle */
.subtitle{
    text-align:center;
    color:#B0B0B0;
    font-size:18px;
    margin-bottom:25px;
}

/* Detect Button */
.stButton > button{
    width:100%;
    height:55px;
    border:none;
    border-radius:12px;
    font-size:18px;
    font-weight:600;
    color:white;
    background:linear-gradient(90deg,#2563EB,#4F8BF9);
}

.stButton > button:hover{
    color:white;
}

/* Result Card */
.result-box{
    margin-top:25px;
    padding:25px;
    border-radius:15px;
    background:#1F2937;
    border-left:6px solid #4F8BF9;
    text-align:center;
}

/* Footer */
.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# -------------------- Sidebar --------------------

with st.sidebar:

    st.title("🌍 About")

    st.write("""
This application detects the language of text using:

- TF-IDF Vectorizer
- Linear Support Vector Classifier
- Scikit-learn
- Streamlit
""")

    st.divider()

    st.metric(
        label="Model Accuracy",
        value="98.60%"
    )

    st.divider()

    st.write("### 👨‍💻 Developer")
    st.write("**Syed Ateeb Fatmi**")

# -------------------- Title --------------------

st.markdown(
    '<div class="title">🌍 Language Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect the language of any text using Machine Learning and NLP.</div>',
    unsafe_allow_html=True
)

# -------------------- Instructions --------------------

st.info(
    "💡 Enter a sentence in any supported language and click **Detect Language**."
)

# -------------------- User Input --------------------

user_input = st.text_area(
    label="✍️ Enter Text",
    placeholder="Type or paste text here...",
    height=220
)

# -------------------- Prediction --------------------

if st.button("🔍 Detect Language", use_container_width=True):

    if user_input.strip() == "":

        st.warning("⚠️ Please enter some text.")

    else:

        try:

            # Transform text
            text_vector = tfidf.transform([user_input])

            # Predict language
            prediction = model.predict(text_vector)[0]

            # Display Result
            st.markdown(
                f"""
                <div class="result-box">

                <h3>🌍 Prediction Result</h3>

                <hr>

                <h4>Detected Language</h4>

                <h1 style="color:#4F8BF9;">
                {prediction}
                </h1>

                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# -------------------- Footer --------------------

st.markdown("---")

st.markdown("""
<div class="footer">

Created by <b>Syed Ateeb Fatmi</b>

<br><br>

Machine Learning • NLP • Streamlit

</div>
""", unsafe_allow_html=True)