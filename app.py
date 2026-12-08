import streamlit as st
import joblib
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Smart SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)

# --------------------------------
# LOAD MODEL AND VECTORIZER
# --------------------------------

MODEL_PATH = (
    "model/spam_model.pkl"
    if os.path.exists("model/spam_model.pkl")
    else "spam_model.pkl"
)

VECTORIZER_PATH = (
    "model/tfidf_vectorizer.pkl"
    if os.path.exists("model/tfidf_vectorizer.pkl")
    else "tfidf_vectorizer.pkl"
)
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# --------------------------------
# SESSION STATE
# --------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "message" not in st.session_state:
    st.session_state.message = ""

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #eaf2ff, #f5f0ff);
    color: #172554;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #172554;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #475569;
    font-size: 17px;
}

/* Text area */
.stTextArea textarea {
    background-color: #ffffff !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border: 2px solid #64748b !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    caret-color: #2563eb !important;
}

/* Placeholder */
.stTextArea textarea::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    opacity: 1 !important;
}

/* Text area label */
.stTextArea label {
    color: #172554 !important;
    font-weight: bold !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #dbeafe;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    font-weight: bold;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #cbd5e1;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:
    st.title("📩 SMS Detector")

    st.write("AI-powered SMS spam detection system.")

    st.divider()

    st.subheader("About Project")

    st.write("""
    This project uses Machine Learning
    to classify SMS messages as:

    - Normal Message
    - Spam Message
    """)

    st.divider()

    st.caption("Built using Python, TF-IDF and Logistic Regression.")

# --------------------------------
# MAIN HEADING
# --------------------------------

st.markdown(
    '<div class="main-title">📩 Smart SMS Spam Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect unwanted SMS messages using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# --------------------------------
# MESSAGE INPUT
# --------------------------------

st.subheader("💬 Enter Your SMS Message")

message = st.text_area(
    "Type or paste your SMS message below:",
    key="message",
    height=150,
    placeholder="Example: Congratulations! You have won a prize..."
)

# --------------------------------
# PREDICTION
# --------------------------------

col1, col2 = st.columns(2)

with col1:
    predict_button = st.button(
        "🔍 Check Message",
        use_container_width=True
    )

with col2:
    clear_button = st.button(
        "🧹 Clear Message",
        use_container_width=True
    )

if clear_button:
    st.session_state.message = ""
    st.rerun()

if predict_button:

    if message.strip() == "":
        st.warning("⚠️ Please enter a message first.")

    else:
        # Convert message into TF-IDF features
        message_vector = vectorizer.transform([message])

        # Predict message
        prediction = model.predict(message_vector)[0]

        # Get spam probability
        probabilities = model.predict_proba(message_vector)[0]
        spam_probability = probabilities[1] * 100

        if prediction == 1:
            result = "SPAM"
        else:
            result = "NORMAL"

        # Save history
        st.session_state.history.insert(
            0,
            {
                "message": message,
                "result": result,
                "probability": spam_probability
            }
        )

        # Display result
        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.error("🚨 This message is classified as SPAM!")
        else:
            st.success("✅ This message is classified as NORMAL.")

        st.write("**Estimated spam probability:**")

        st.progress(int(spam_probability))

        st.write(f"{spam_probability:.2f}%")

# --------------------------------
# STATISTICS
# --------------------------------

st.divider()
st.subheader("📈 Prediction Statistics")

total = len(st.session_state.history)

spam_count = sum(
    item["result"] == "SPAM"
    for item in st.session_state.history
)

normal_count = sum(
    item["result"] == "NORMAL"
    for item in st.session_state.history
)

c1, c2, c3 = st.columns(3)

c1.metric("Total Checked", total)
c2.metric("Spam Messages", spam_count)
c3.metric("Normal Messages", normal_count)

# --------------------------------
# PREDICTION HISTORY
# --------------------------------

st.divider()
st.subheader("🕘 Prediction History")

if st.session_state.history:

    for index, item in enumerate(st.session_state.history):

        with st.expander(
            f"{index + 1}. {item['result']} — {item['probability']:.2f}% spam probability"
        ):

            st.write("**Message:**")
            st.write(item["message"])

            st.write("**Prediction:**", item["result"])

            st.write(
                f"**Estimated spam probability:** {item['probability']:.2f}%"
            )

    if st.button("🗑️ Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No prediction history available yet.")

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    "<center>Smart SMS Spam Detection | Machine Learning Project</center>",
    unsafe_allow_html=True
)
