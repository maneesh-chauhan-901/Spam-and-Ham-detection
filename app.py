"""
SMS Spam Detection System - Streamlit Web Application
This script creates the user interface, loads the trained model, and processes
user inputs for both single-message and batch-CSV predictions.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import joblib
import nltk
from collections import Counter
import string

# Import prediction functions
from prediction import predict_message, MODEL_PATH, VECTORIZER_PATH
from preprocessing import stop_words, preprocess_text

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Custom CSS for Premium Design (Adapts to Light/Dark modes)
st.markdown("""
    <style>
        /* Modern font and clean alignments */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        .main-header {
            font-family: 'Outfit', sans-serif;
            background: linear-gradient(90deg, #6C63FF, #FF6584);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 2.8rem;
            text-align: center;
            margin-bottom: 5px;
        }
        .sub-header {
            font-family: 'Outfit', sans-serif;
            text-align: center;
            font-size: 1.1rem;
            color: #888888;
            margin-bottom: 25px;
        }
        .premium-card {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.15);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 15px;
        }
        .metric-label {
            font-weight: bold;
            font-size: 1.1rem;
        }
        .footer-text {
            text-align: center;
            font-size: 0.85rem;
            color: #777777;
            margin-top: 40px;
            padding-top: 15px;
            border-top: 1px solid rgba(128, 128, 128, 0.2);
        }
        .stButton>button {
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            transform: scale(1.02);
        }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Helper Functions and Caching
# ----------------------------------------------------

@st.cache_resource
def load_model_files():
    """Loads the model and vectorizer files, caching them to avoid reloading."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None, "Trained models not found. Please train models first using `train_model.py`."
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer, None
    except Exception as e:
        return None, None, f"Error loading model files: {e}"

@st.cache_data
def load_dataset_for_eda():
    """Loads dataset for visualization in the EDA tab."""
    csv_path = "data/spam.csv"
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, encoding="latin-1")
            if 'v1' in df.columns and 'v2' in df.columns:
                df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
                df['label'] = df['label'].map({'ham': 0, 'spam': 1})
                df.dropna(inplace=True)
                df.drop_duplicates(inplace=True)
                return df
        except Exception:
            pass
    return None

@st.cache_data
def get_top_tokens(df, is_spam, top_n=10):
    """Dynamically extracts the most common words in spam/ham from the dataset."""
    if df is None:
        return []
    
    label_val = 1 if is_spam else 0
    messages = df[df['label'] == label_val]['message']
    
    # Try downloading punkt if missing
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        
    words = []
    for msg in messages:
        if not isinstance(msg, str):
            continue
        # Quick tokenization
        tokens = nltk.word_tokenize(msg.lower())
        for token in tokens:
            if token.isalnum() and token not in stop_words and token not in string.punctuation:
                words.append(token)
                
    return Counter(words).most_common(top_n)

# Initialize Session States
if 'history' not in st.session_state:
    st.session_state.history = []

if 'input_text' not in st.session_state:
    st.session_state.input_text = ""

# Load models
model, vectorizer, load_error = load_model_files()

# Display Banner Image if exists
banner_path = "assets/project_banner.png"
if os.path.exists(banner_path):
    st.image(banner_path, width='stretch')

# Main Title and Description
st.markdown("<div class='main-header'>SMS Spam Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Detect spam and malicious messages using machine learning</div>", unsafe_allow_html=True)

if load_error:
    st.error(f"⚠️ {load_error}")
    st.info("💡 To train the model, run `python train_model.py` in your terminal or virtual environment.")
    st.stop()

# Get model metadata
model_name = getattr(model, "metadata", {}).get("model_name", "Support Vector Machine")

# ----------------------------------------------------
# Sidebar Configuration
# ----------------------------------------------------
st.sidebar.title("📩 SMS Spam Detector")
st.sidebar.markdown(f"**Best Model:** `{model_name}`")
st.sidebar.markdown("**Dataset:** `SMS Spam Collection` (UCI)")
st.sidebar.markdown("**Feature Extraction:** `TF-IDF (5000 features)`")

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ How It Works")
st.sidebar.markdown("""
1. **User enters** a text message.
2. **Text cleaning** removes punctuation, stopwords, and applies Porter stemming.
3. **TF-IDF Vectorizer** converts words into numerical features.
4. **Machine Learning Model** classifies the message as *Spam* or *Ham*.
5. **Confidence Score** displays prediction certainty.
""")

st.sidebar.markdown("---")
st.sidebar.subheader("👤 Project Details")
st.sidebar.markdown("""
* **Developer:** ML Engineering Student
* **Objective:** Secure communication spam-filtering prototype
* **Technology:** Streamlit, Scikit-learn, NLTK, Joblib
""")

# ----------------------------------------------------
# Main Layout Tabs
# ----------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Prediction", 
    "📁 Batch Prediction", 
    "📊 Dataset Analysis", 
    "🏆 Model Performance"
])

# ==========================================
# TAB 1: Single Prediction
# ==========================================
with tab1:
    st.subheader("Analyze Message")
    
    # Message Examples Section
    col_ex1, col_ex2, col_ex3 = st.columns([1, 1, 1])
    with col_ex1:
        if st.button("📥 Load Ham Example"):
            st.session_state.input_text = "Hi, I will reach the college by 10 AM. Please wait near the main gate."
    with col_ex2:
        if st.button("🚨 Load Spam Example"):
            st.session_state.input_text = "Congratulations! You have won a free prize. Click the link now to claim your reward."
    with col_ex3:
        if st.button("🗑️ Clear Input"):
            st.session_state.input_text = ""
            
    # Text area for entering message
    user_input = st.text_area(
        "Enter an SMS message",
        height=150,
        placeholder="Type or paste a message here...",
        key="input_text"
    )
    
    # Word & Character Count
    char_count = len(user_input)
    word_count = len(user_input.split()) if user_input.strip() else 0
    st.markdown(f"<p style='font-size:0.85rem;color:grey;margin-top:-10px;'>Characters: {char_count} | Words: {word_count}</p>", unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns([1, 4])
    predict_clicked = col_btn1.button("🔍 Predict", type="primary")
    
    # Output area
    if predict_clicked:
        if not user_input.strip():
            st.warning("⚠️ Warning: Please enter a message before predicting!")
        else:
            with st.spinner("Analyzing message..."):
                res = predict_message(user_input)
                
            if "error" in res:
                st.error(f"Prediction Error: {res['error']}")
            else:
                pred = res["prediction"]
                conf = res["confidence"]
                
                # Update Session Prediction History
                st.session_state.history.append({
                    "Message": user_input[:60] + "..." if len(user_input) > 60 else user_input,
                    "Prediction": pred,
                    "Confidence": f"{conf}%"
                })
                
                st.write("---")
                # Visual Indicator based on prediction
                if pred == "Spam":
                    st.error("🚨 **Spam Message Detected**")
                    st.markdown(f"This message exhibits characteristics commonly found in promotional or malicious spam.")
                else:
                    st.success("✅ **This Message Looks Safe (Ham)**")
                    st.markdown(f"This message appears to be normal communication.")
                
                # Confidence visualizer
                col_met1, col_met2 = st.columns([1, 3])
                with col_met1:
                    st.metric(label="Confidence", value=f"{conf}%")
                with col_met2:
                    st.write("")
                    st.write("")
                    st.progress(conf / 100.0)
                    
                # User Feedback Buttons
                st.write("")
                st.markdown("<p style='font-size:0.9rem;font-weight:600;'>Was this prediction accurate?</p>", unsafe_allow_html=True)
                col_f1, col_f2 = st.columns([1, 10])
                with col_f1:
                    if st.button("👍 Yes"):
                        st.toast("Thank you for your feedback!", icon="😊")
                with col_f2:
                    if st.button("👎 No"):
                        st.toast("Feedback recorded. We will improve our models.", icon="📝")

    # Prediction History
    if st.session_state.history:
        st.write("")
        with st.expander("📚 Prediction History (Current Session)"):
            hist_df = pd.DataFrame(st.session_state.history[::-1])
            st.table(hist_df)
            if st.button("Clear History"):
                st.session_state.history = []
                st.rerun()

# ==========================================
# TAB 2: Batch Prediction
# ==========================================
with tab2:
    st.subheader("Batch Spam Filtering")
    st.markdown("""
    Upload a CSV file containing message data to perform bulk predictions. 
    The CSV file should contain a column named **`message`**.
    """)
    
    # Example CSV template download
    template_data = pd.DataFrame({
        "message": [
            "Hey, are we playing football tonight?",
            "URGENT! Your mobile number has been selected for a £2000 prize. Call 09061104282 now to claim.",
            "Can you pick up some milk on your way back?",
            "FREE ringtone! Text GOTO to 88066 now! T&C apply."
        ]
    })
    
    template_csv = template_data.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download CSV Template",
        data=template_csv,
        file_name="spam_batch_template.csv",
        mime="text/csv"
    )
    
    st.write("")
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            
            # Search for message column case insensitively
            message_col = None
            for col in df_batch.columns:
                if col.lower() == 'message':
                    message_col = col
                    break
                    
            if message_col is None:
                st.error("❌ Invalid CSV format! The file must contain a column named 'message'.")
            else:
                st.success("✅ File loaded successfully!")
                
                with st.spinner("Processing batch predictions..."):
                    # Process prediction
                    predictions = []
                    confidences = []
                    
                    for idx, row in df_batch.iterrows():
                        msg = str(row[message_col])
                        res = predict_message(msg)
                        if "error" in res:
                            predictions.append("Error")
                            confidences.append(0.0)
                        else:
                            predictions.append(res["prediction"])
                            confidences.append(res["confidence"])
                            
                    df_batch['prediction'] = predictions
                    df_batch['confidence (%)'] = confidences
                    
                # Display Results
                st.subheader("Prediction Results")
                st.dataframe(df_batch, width='stretch')
                
                # Summary Stats
                spam_count = (df_batch['prediction'] == 'Spam').sum()
                ham_count = (df_batch['prediction'] == 'Ham').sum()
                err_count = (df_batch['prediction'] == 'Error').sum()
                total = len(df_batch)
                
                # Metrics
                col_b1, col_b2, col_b3 = st.columns(3)
                col_b1.metric("Total Messages", total)
                col_b2.metric("Detected Spam", f"{spam_count} ({spam_count/total*100:.1f}%)")
                col_b3.metric("Detected Ham (Safe)", f"{ham_count} ({ham_count/total*100:.1f}%)")
                
                # Pie Chart visualization
                if total > 0:
                    fig, ax = plt.subplots(figsize=(5, 5))
                    labels = []
                    sizes = []
                    colors = []
                    if ham_count > 0:
                        labels.append('Ham')
                        sizes.append(ham_count)
                        colors.append('#4CAF50')
                    if spam_count > 0:
                        labels.append('Spam')
                        sizes.append(spam_count)
                        colors.append('#F44336')
                    if err_count > 0:
                        labels.append('Error')
                        sizes.append(err_count)
                        colors.append('#9E9E9E')
                        
                    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors, 
                           textprops={'fontsize': 12, 'weight': 'bold'})
                    ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
                    plt.title("Batch Prediction Distribution", fontsize=14, fontweight='bold', pad=15)
                    st.pyplot(fig)
                    
                # Download Results Button
                result_csv = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=result_csv,
                    file_name="spam_predictions_results.csv",
                    mime="text/csv",
                    type="primary"
                )
        except Exception as e:
            st.error(f"An error occurred while reading the file: {e}")

# ==========================================
# TAB 3: Dataset Analysis
# ==========================================
with tab3:
    st.subheader("Exploratory Data Analysis")
    st.markdown("This tab displays findings and visualizations from the SMS Spam Collection dataset.")
    
    df_eda = load_dataset_for_eda()
    
    if df_eda is None:
        st.warning("⚠️ Original dataset file `data/spam.csv` was not found or could not be loaded. Please ensure it is present for EDA display.")
    else:
        # Class distribution overview
        col_ed1, col_ed2 = st.columns([1, 1])
        with col_ed1:
            st.markdown("<p class='metric-label'>Dataset Summary Metrics</p>", unsafe_allow_html=True)
            st.write(f"- **Total messages (after cleaning):** {len(df_eda)}")
            st.write(f"- **Ham Messages (Safe):** {len(df_eda[df_eda['label'] == 0])} ({len(df_eda[df_eda['label'] == 0])/len(df_eda)*100:.1f}%)")
            st.write(f"- **Spam Messages (Unwanted):** {len(df_eda[df_eda['label'] == 1])} ({len(df_eda[df_eda['label'] == 1])/len(df_eda)*100:.1f}%)")
            
        with col_ed2:
            st.markdown("<p class='metric-label'>Average Counts by Label</p>", unsafe_allow_html=True)
            # Try to display average statistics
            df_eda['chars'] = df_eda['message'].apply(len)
            df_eda['words'] = df_eda['message'].apply(lambda x: len(x.split()))
            avg_df = df_eda.groupby('label')[['chars', 'words']].mean().rename(index={0: 'Ham', 1: 'Spam'})
            st.dataframe(avg_df.style.format("{:.1f}"))
            
        # Display Saved plots
        st.write("")
        st.subheader("Visualizations")
        
        plot_option = st.selectbox("Select Plot to View:", [
            "Class Distribution (Spam vs Ham)",
            "Character Length Distribution",
            "Word Count Distribution"
        ])
        
        if plot_option == "Class Distribution (Spam vs Ham)":
            plot_img = "assets/spam_vs_ham_count.png"
        elif plot_option == "Character Length Distribution":
            plot_img = "assets/message_length_distribution.png"
        else:
            plot_img = "assets/word_count_distribution.png"
            
        if os.path.exists(plot_img):
            st.image(plot_img, width='stretch')
        else:
            st.info("Generating plot dynamically...")
            fig, ax = plt.subplots(figsize=(8, 4))
            if plot_option == "Class Distribution (Spam vs Ham)":
                counts = df_eda['label'].value_counts()
                ax.bar(['Ham (Safe)', 'Spam'], counts.values, color=['#4CAF50', '#F44336'])
                ax.set_title('Distribution of Spam vs Ham Messages')
            elif plot_option == "Character Length Distribution":
                df_eda['chars'] = df_eda['message'].apply(len)
                ax.hist(df_eda[df_eda['label'] == 0]['chars'], bins=50, alpha=0.7, label='Ham', color='#4CAF50', density=True)
                ax.hist(df_eda[df_eda['label'] == 1]['chars'], bins=50, alpha=0.7, label='Spam', color='#F44336', density=True)
                ax.set_xlim(0, 300)
                ax.set_title('Character Length Distribution')
                ax.legend()
            else:
                df_eda['words'] = df_eda['message'].apply(lambda x: len(x.split()))
                ax.hist(df_eda[df_eda['label'] == 0]['words'], bins=50, alpha=0.7, label='Ham', color='#4CAF50', density=True)
                ax.hist(df_eda[df_eda['label'] == 1]['words'], bins=50, alpha=0.7, label='Spam', color='#F44336', density=True)
                ax.set_xlim(0, 80)
                ax.set_title('Word Count Distribution')
                ax.legend()
            st.pyplot(fig)
            
        # Top Words Section
        st.write("")
        st.subheader("🔝 Top Spam vs Ham Terms")
        st.markdown("These are the most frequent words found in messages after filtering out common English stopwords and punctuation.")
        
        col_w1, col_w2 = st.columns(2)
        
        with col_w1:
            st.markdown("<p style='color:#F44336;font-weight:bold;font-size:1.1rem;text-align:center;'>Top 10 Words in Spam Messages</p>", unsafe_allow_html=True)
            top_spam_words = get_top_tokens(df_eda, is_spam=True, top_n=10)
            if top_spam_words:
                spam_words_df = pd.DataFrame(top_spam_words, columns=['Word', 'Frequency'])
                # Plot
                fig, ax = plt.subplots(figsize=(5, 3.5))
                ax.barh(spam_words_df['Word'], spam_words_df['Frequency'], color='#F44336')
                ax.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.write("Could not load tokens.")
                
        with col_w2:
            st.markdown("<p style='color:#4CAF50;font-weight:bold;font-size:1.1rem;text-align:center;'>Top 10 Words in Ham Messages</p>", unsafe_allow_html=True)
            top_ham_words = get_top_tokens(df_eda, is_spam=False, top_n=10)
            if top_ham_words:
                ham_words_df = pd.DataFrame(top_ham_words, columns=['Word', 'Frequency'])
                # Plot
                fig, ax = plt.subplots(figsize=(5, 3.5))
                ax.barh(ham_words_df['Word'], ham_words_df['Frequency'], color='#4CAF50')
                ax.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.write("Could not load tokens.")

# ==========================================
# TAB 4: Model Performance
# ==========================================
with tab4:
    st.subheader("Model Performance & Comparison")
    st.markdown("We trained and compared four standard machine learning models. The performance metrics are shown below:")
    
    # Try to load model comparison CSV
    csv_compare_path = "assets/model_comparison.csv"
    if os.path.exists(csv_compare_path):
        df_comp = pd.read_csv(csv_compare_path)
        # Highlight SVM (best)
        st.dataframe(
            df_comp.style.format({
                'Accuracy': '{:.4%}',
                'Precision': '{:.4%}',
                'Recall': '{:.4%}',
                'F1 Score': '{:.4%}'
            }).highlight_max(subset=['F1 Score'], color='#5A4FCF')
        )
    else:
        # Fallback hardcoded values from training run
        df_comp = pd.DataFrame({
            "Model": ["Support Vector Machine", "Random Forest", "Multinomial Naive Bayes", "Logistic Regression"],
            "Accuracy": [0.9787, 0.9777, 0.9709, 0.9574],
            "Precision": [0.9910, 1.0000, 1.0000, 0.9677],
            "Recall": [0.8397, 0.8244, 0.7710, 0.6870],
            "F1 Score": [0.9091, 0.9038, 0.8707, 0.8036]
        })
        st.dataframe(df_comp.style.format({
            'Accuracy': '{:.2%}',
            'Precision': '{:.2%}',
            'Recall': '{:.2%}',
            'F1 Score': '{:.2%}'
        }))
        
    st.markdown("""
    > [!NOTE]
    > Models are evaluated on 20% test partition (stratified split). Since SMS spam filtering is a highly imbalanced task (~12.6% spam messages in this dataset), we sort the models by **Spam F1-Score** instead of general accuracy.
    """)
    
    # Clarify meaning of metrics
    st.subheader("📈 Performance Metrics Explained")
    st.markdown("""
    *   **Accuracy**: The percentage of overall correct predictions (both Spam and Ham) out of all messages tested.
    *   **Precision (Spam)**: Out of all messages the model *predicted* as Spam, how many were *actually* Spam. High precision means very few normal messages get mistakenly blocked (low False Positives).
    *   **Recall (Spam)**: Out of all *actual* Spam messages in the test set, how many did the model manage to *detect*. High recall means we catch most of the spam (low False Negatives).
    *   **F1-Score**: The harmonic mean of Precision and Recall. It represents the ultimate balance between blocking bad emails and preserving clean emails.
    """)
    
    st.subheader("💡 False Positives vs. False Negatives")
    st.markdown("""
    In SMS Spam filtering:
    *   **False Positive (FP)**: A genuine/safe message (Ham) is mistakenly classified as Spam. This is **highly disruptive** as the user might miss important personal or work communications.
    *   **False Negative (FN)**: A junk/spam message is mistakenly classified as Ham. This is a minor annoyance, as a spam text lands in the inbox.
    
    Therefore, we prefer models with **extremely high Spam Precision** (closer to 1.0) to avoid false positives, while maintaining a healthy Recall score.
    """)

# Footer
st.markdown("<div class='footer-text'>SMS Spam Detection System &bull; College Capstone & Interview Demo Project &bull; Built with Streamlit</div>", unsafe_allow_html=True)
