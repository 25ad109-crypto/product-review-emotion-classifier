import os
import re
import html
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Product Review Emotion Classifier",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM DASHBOARD DESIGN
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.dashboard-title {
    font-size: 34px;
    font-weight: bold;
    color: #243b64;
}

.dashboard-subtitle {
    color: #64748b;
    font-size: 16px;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():

    model = joblib.load("svm_emotion_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


MODEL_FILE = "svm_emotion_model.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"

if not os.path.exists(MODEL_FILE):
    st.error("SVM model file not found. Run train_model.py first.")
    st.stop()

if not os.path.exists(VECTORIZER_FILE):
    st.error("TF-IDF vectorizer file not found. Run train_model.py first.")
    st.stop()

model, vectorizer = load_model()


# ==================================================
# 4. TEXT PREPROCESSING
# ==================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==================================================
# 5. EMOTION PREDICTION
# ==================================================

def predict_emotion(text):

    processed_text = clean_text(text)

    if not processed_text:
        return "Invalid / Empty Review"

    features = vectorizer.transform([processed_text])

    prediction = model.predict(features)

    return prediction[0]


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("😊 Emotion Classifier")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard Home",
        "🔍 Emotion Prediction",
        "📁 Dataset Analysis",
        "📊 Model Performance",
        "📥 Download Results"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Model: SVM\n\n"
    "Feature Extraction: TF-IDF\n\n"
    "Application: Product Review Emotion Classification"
)


# ==================================================
# 7. DASHBOARD HOME
# ==================================================

if page == "🏠 Dashboard Home":

    st.markdown(
        '<p class="dashboard-title">Product Review Emotion Classifier</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="dashboard-subtitle">'
        'AI-powered customer emotion analysis using NLP and Machine Learning.'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Project Overview")

    st.write("""
    This application analyzes customer product reviews and identifies
    the emotions expressed in the review text.

    The system uses Natural Language Processing, TF-IDF feature extraction,
    and a Support Vector Machine classifier.
    """)

    st.subheader("Emotion Categories")

    emotions = [
        "Anger",
        "Disgust",
        "Fear",
        "Joy",
        "Neutral",
        "Sadness",
        "Surprise"
    ]

    columns = st.columns(4)

    for i, emotion in enumerate(emotions):

        with columns[i % 4]:
            st.info(emotion)

    st.divider()

    st.subheader("System Architecture")

    st.markdown("""
    **Product Review Dataset**

    ⬇

    **Text Preprocessing**

    ⬇

    **TF-IDF Feature Extraction**

    ⬇

    **SVM Classification**

    ⬇

    **Emotion Prediction**

    ⬇

    **Performance Evaluation**
    """)

    st.success("Trained SVM model loaded successfully!")


# ==================================================
# 8. EMOTION PREDICTION
# ==================================================

elif page == "🔍 Emotion Prediction":

    st.header("Emotion Prediction")

    st.write("Enter a customer review to identify its emotion.")

    review = st.text_area(
        "Product Review",
        placeholder="Example: This product is amazing. I really love it!"
    )

    if st.button("Analyze Emotion", type="primary"):

        if review.strip():

            emotion = predict_emotion(review)

            st.success("Emotion Prediction Completed")

            st.subheader("Predicted Emotion")

            st.markdown(
                f"<h2 style='color:green'>{emotion.upper()}</h2>",
                unsafe_allow_html=True
            )

            result_df = pd.DataFrame({
                "Product Review": [review],
                "Predicted Emotion": [emotion]
            })

            st.dataframe(result_df, use_container_width=True)

        else:

            st.warning("Please enter a product review.")


# ==================================================
# 9. DATASET ANALYSIS
# ==================================================

elif page == "📁 Dataset Analysis":

    st.header("Dataset Analysis")

    uploaded_file = st.file_uploader(
        "Upload Product Review CSV",
        type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.subheader("Original Dataset")

        st.dataframe(df.head(10), use_container_width=True)

        if "reviews.text" not in df.columns:

            st.error("Dataset must contain the reviews.text column.")

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Reviews", len(df))

            col2.metric(
                "Missing Reviews",
                df["reviews.text"].isna().sum()
            )

            col3.metric("Total Columns", len(df.columns))

            if st.button("Generate Emotion Labels", type="primary"):

                with st.spinner("Analyzing reviews..."):

                    df["processed_text"] = df["reviews.text"].apply(clean_text)

                    df["Emotion"] = df["processed_text"].apply(
                        predict_emotion
                    )

                st.success("Emotion labels generated!")

                st.subheader("Emotion Labelled Dataset")

                st.dataframe(df, use_container_width=True)

                st.subheader("Emotion Distribution")

                counts = df["Emotion"].value_counts()

                fig, ax = plt.subplots(figsize=(9, 5))

                counts.plot(kind="bar", ax=ax)

                ax.set_title("Distribution of Customer Emotions")
                ax.set_xlabel("Emotion")
                ax.set_ylabel("Number of Reviews")

                plt.xticks(rotation=35)
                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Emotion Labelled Dataset",
                    data=csv,
                    file_name="emotion_labelled_dataset.csv",
                    mime="text/csv"
                )


# ==================================================
# 10. MODEL PERFORMANCE
# ==================================================

elif page == "📊 Model Performance":

    st.header("Model Performance Evaluation")

    performance_file = "model_performance_results.csv"

    if os.path.exists(performance_file):

        results = pd.read_csv(performance_file)

        st.subheader("Evaluation Metrics")

        metrics = {}

        for _, row in results.iterrows():

            metrics[str(row["Metric"]).strip().lower()] = float(row["Score"])

        c1, c2, c3, c4 = st.columns(4)

        metric_columns = [
            ("accuracy", c1),
            ("precision", c2),
            ("recall", c3),
            ("f1 score", c4)
        ]

        for name, column in metric_columns:

            value = metrics.get(name)

            if value is not None:

                column.metric(
                    name.title(),
                    f"{value * 100:.2f}%"
                )

        st.subheader("Performance Chart")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(results["Metric"], results["Score"] * 100)

        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        ax.set_title("SVM Model Performance")

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.warning("Performance results CSV not found.")

    st.divider()

    st.subheader("Confusion Matrix")

    prediction_file = "final_test_predictions.csv"

    if os.path.exists(prediction_file):

        df = pd.read_csv(prediction_file)

        required = ["Emotion", "Predicted_Emotion"]

        if all(col in df.columns for col in required):

            labels = sorted(
                set(df["Emotion"].dropna()) |
                set(df["Predicted_Emotion"].dropna())
            )

            cm = confusion_matrix(
                df["Emotion"],
                df["Predicted_Emotion"],
                labels=labels
            )

            fig, ax = plt.subplots(figsize=(9, 6))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=labels,
                yticklabels=labels,
                ax=ax
            )

            ax.set_xlabel("Predicted Emotion")
            ax.set_ylabel("Reference Emotion")
            ax.set_title("Emotion Classification Confusion Matrix")

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            st.subheader("Classification Report")

            report = classification_report(
                df["Emotion"],
                df["Predicted_Emotion"],
                zero_division=0,
                output_dict=True
            )

            st.dataframe(
                pd.DataFrame(report).transpose(),
                use_container_width=True
            )

        else:

            st.warning("Required prediction columns are missing.")

    else:

        st.warning("Test prediction CSV not found.")


# ==================================================
# 11. DOWNLOAD RESULTS
# ==================================================

elif page == "📥 Download Results":

    st.header("Download Project Results")

    files = [
        "labelled_train.csv",
        "labelled_test.csv",
        "final_test_predictions.csv",
        "model_performance_results.csv",
        "confusion_matrix.png"
    ]

    for filename in files:

        if os.path.exists(filename):

            with open(filename, "rb") as file:

                st.download_button(
                    label=f"Download {filename}",
                    data=file.read(),
                    file_name=filename,
                    key=filename
                )

        else:

            st.warning(f"{filename} is not available.")


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.markdown(
    "<center>Product Review Emotion Classifier | "
    "NLP + TF-IDF + SVM</center>",
    unsafe_allow_html=True
)