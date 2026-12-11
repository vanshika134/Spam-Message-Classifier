
import streamlit as st
import joblib

from preprocessing import clean_text


# 1. Page configuration
st.set_page_config(
    page_title="Spam Message Classifier",
    page_icon="📩",
    layout="centered"
)


# 2. Load trained model
@st.cache_resource
def load_model():
    return joblib.load("spam_model.pkl")


model = load_model()


# 3. Application heading
st.title("📩 Spam Message Classifier")

st.write(
    "An NLP and Machine Learning application "
    "that identifies whether a message is Spam or Ham."
)

st.divider()


# 4. Message input
st.subheader("Enter Your Message")

message = st.text_area(
    "Paste your SMS or message below:",
    height=150,
    placeholder="Example: Congratulations! You have won a free prize..."
)


# 5. Prediction button
if st.button("🔍 Check Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        # Preprocess input
        cleaned_message = clean_text(message)

        if not cleaned_message.strip():
            st.warning(
                "This message contains no usable text after cleaning. "
                "Please enter another message."
            )

        else:
            # Predict category
            prediction = model.predict([cleaned_message])[0]

            # Get class probabilities
            probabilities = model.predict_proba([cleaned_message])[0]

            # Find probability of predicted class
            class_index = list(model.classes_).index(prediction)
            confidence = probabilities[class_index] * 100

            st.divider()
            st.subheader("Prediction Result")

            if prediction == "spam":
                st.error("🚨 This message is classified as SPAM!")

            else:
                st.success("✅ This message is classified as NOT SPAM (HAM).")

            st.metric(
                label="Model confidence score",
                value=f"{confidence:.2f}%"
            )

            # Show both class probabilities
            st.write("### Probability Breakdown")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                st.write(f"{label.upper()}: {probability * 100:.2f}%")
                st.progress(float(probability))


# 6. Footer
st.divider()

st.caption(
    "Built using Python, NLTK, Scikit-learn, "
    "TF-IDF, Naive Bayes and Streamlit."
)
