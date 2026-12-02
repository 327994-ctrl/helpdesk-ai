
from pathlib import Path
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# Page setup
# -----------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI uses machine learning to classify support requests "
    "into Technology, Billing, or Account Access."
)

st.write(
    "Enter a support request below to see which category "
    "the AI predicts."
)


# -----------------------------
# Load and validate dataset
# -----------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file is missing. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    if not csv_contents.strip():
        st.error("The tickets.csv file is empty.")
        st.stop()

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

except Exception:
    st.error(
        "Unable to read tickets.csv. "
        "Please check that it is a valid CSV file."
    )
    st.stop()


required_columns = {"request", "category"}

if not required_columns.issubset(df.columns):
    st.error(
        "Invalid dataset. The CSV must contain "
        "the columns request and category."
    )
    st.stop()


if df[list(required_columns)].isna().any().any():
    st.error(
        "Invalid dataset. Requests and categories "
        "cannot contain missing values."
    )
    st.stop()


df["request"] = df["request"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()

if (df["request"] == "").any() or (df["category"] == "").any():
    st.error(
        "Invalid dataset. Requests and categories "
        "cannot contain blank values."
    )
    st.stop()


expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset. The CSV must contain exactly "
        "90 requests: 30 Technology, 30 Billing, "
        "and 30 Account Access."
    )
    st.stop()


# -----------------------------
# Train and evaluate AI model
# -----------------------------

@st.cache_resource
def train_model(csv_data):

    data = pd.read_csv(StringIO(csv_data))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# -----------------------------
# Dataset information
# -----------------------------

st.divider()

st.header("Dataset Overview")

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.subheader("Model Evaluation")

col1, col2 = st.columns(2)

col1.metric("Test Accuracy", f"{accuracy:.1%}")
col2.metric("Test Examples", test_examples)

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)


# -----------------------------
# Request classification
# -----------------------------

st.divider()

st.header("Classify a Support Request")

request_text = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder="Example: My computer keeps freezing when I open programs."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not request_text.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([request_text.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)


# -----------------------------
# Example requests
# -----------------------------

st.divider()

st.header("Example Requests")

st.write("Try entering one of these requests:")

st.markdown("""
1. My laptop keeps crashing when I open applications.

2. I was charged twice for my monthly subscription.

3. I forgot my password and cannot sign in.
""")


# -----------------------------
# How it works
# -----------------------------

st.divider()

st.header("How It Works")

st.write("""
1. **Dataset:** The app loads 90 fictional support requests
   from tickets.csv.

2. **Training:** The dataset is split into 80% training data
   and 20% testing data.

3. **TF-IDF:** Text is converted into numerical features
   that the machine learning model can understand.

4. **Classification:** Logistic Regression learns patterns
   from the training requests and predicts a category.

5. **Evaluation:** The model is evaluated using the
   separate testing data.
""")


# -----------------------------
# Prototype disclaimer
# -----------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)
