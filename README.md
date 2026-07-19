# SMS Spam Detection System

A complete end-to-end Machine Learning project that classifies SMS messages as **Spam** (unwanted/promotional) or **Ham** (safe/normal). Built using Python, Scikit-learn, and Streamlit, this application is designed for college capstones, research portfolios, and technical interview demonstrations.

---

## 1. Project Title
**SMS Spam Detection System**

## 2. Project Overview
This project consists of an interactive, premium-designed Streamlit web application powered by traditional Machine Learning classifiers. It converts raw messages into numerical representations using TF-IDF and uses a Support Vector Machine (SVM) classifier to predict whether a message is Spam or Ham with associated confidence percentages.

## 3. Problem Statement
The proliferation of unwanted advertisements, scam links, and phishing attempts sent via SMS poses security risks and inconveniences users. Building an automated, lightweight classifier helps identify spam texts before users interact with them. In classification tasks, spam filtering suffers from high class imbalance and high cost of false positives (genuine messages being blocked). This project addresses these challenges through text preprocessing, TF-IDF tuning, class stratification, and evaluation of multiple models.

## 4. Features
* **Interactive Predictor (Single Message)**: Enter text, see live character/word counts, click preset examples, and view predictions styled with success/error alerts, metric scores, and progress bars.
* **Batch Predictor (CSV File Upload)**: Bulk process messages by uploading a CSV. View results, see prediction distribution via a pie chart, and download the annotated CSV.
* **Exploratory Data Analysis (EDA) Page**: Visual distributions of character length, word counts, and class balance. Displays dynamic horizontal bar charts of the top 10 most common words in both spam and ham categories.
* **Model Performance Comparison**: Compare performance metrics (Accuracy, Precision, Recall, F1-Score) across Multinomial Naive Bayes, Logistic Regression, Support Vector Machine, and Random Forest.
* **Robust Error Handling**: Dynamic directories setup, download fallbacks for datasets, and user-friendly error banners.

## 5. Dataset Information
* **Dataset Used**: SMS Spam Collection Dataset (UCI Machine Learning Repository)
* **Dataset Shape**: 5,572 messages (cleaned to 5,169 unique messages)
* **Class Distribution**:
  * Ham (Safe): 87.37% (4,516 messages)
  * Spam (Unwanted): 12.63% (653 messages)
* **Columns**:
  * `label`: Map `ham` to `0` and `spam` to `1`
  * `message`: Raw SMS text

## 6. Technologies Used
* **Python**: Base programming language
* **Pandas & NumPy**: Data cleaning, manipulation, and analysis
* **Scikit-learn**: Feature extraction (TF-IDF), model training, splitting, and metrics
* **NLTK**: Tokenization, Stopwords filtering, and Stemming (PorterStemmer)
* **Matplotlib**: Visualizations
* **Joblib**: Model serialization (saving and loading)
* **Streamlit**: Web Application frontend

---

## 7. Machine Learning Workflow

```
User Input Message
       │
       ▼
Preprocessing (convert lowercase -> tokenize -> filter alphanumeric -> remove stopwords -> Porter Stemmer)
       │
       ▼
TF-IDF Vectorization (maps text into 5000 feature dimensions based on vocabulary fit on training data)
       │
       ▼
Trained Support Vector Machine Classifier
       │
       ▼
Prediction (Spam vs. Ham) + Confidence Score (%)
```

1. **Imports**: Set up libraries and load raw data safely using `latin-1` encoding.
2. **Cleaning**: Eliminate nulls, remove duplicate entries, convert labels into integers, and drop unnamed columns.
3. **EDA**: Calculate lengths, tokenize sentences, and save distribution plots.
4. **Text Preprocessing**: Define a reusable cleaner function to remove noise.
5. **Splitting**: Split into 80/20 train-test sets with **stratification** based on the target class.
6. **Feature Extraction**: Fit a `TfidfVectorizer` **only** on the training set to prevent data leakage.
7. **Model Training**: Train Multinomial Naive Bayes, Logistic Regression, SVM, and Random Forest in a loop.
8. **Evaluation**: Compare models based on Spam F1-Score and Precision.
9. **Saving**: Serialized the vectorizer and best model (`spam_model.pkl`) to disk.

---

## 8. Model Comparison (Actual Metrics)

Evaluation was performed on 1,032 test messages:

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :--- | :--- | :--- | :--- |
| **Support Vector Machine** | **97.87%** | **99.10%** | **83.97%** | **90.91%** |
| **Random Forest** | 97.77% | 100.00% | 82.44% | 90.38% |
| **Multinomial Naive Bayes** | 97.09% | 100.00% | 77.10% | 87.07% |
| **Logistic Regression** | 95.74% | 96.77% | 68.70% | 80.36% |

*   **Best Model**: **Support Vector Machine (SVM)** was chosen since it achieved the highest F1-Score (90.91%) while maintaining a very high precision (99.10%).

---

## 9. Project Structure
```
sms-spam-detection/
│
├── app.py                     # Streamlit frontend app
├── train_model.py             # Script for model training and evaluation
├── preprocessing.py           # Reusable text preprocessing logic
├── prediction.py              # Prediction wrapper loading models
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation & Interview Q&A
├── .gitignore                 # Ignore files in Git
│
├── data/
│   └── spam.csv               # Downloaded SMS dataset
│
├── models/
│   ├── spam_model.pkl         # Saved best ML model
│   └── tfidf_vectorizer.pkl   # Saved TF-IDF vectorizer
│
├── notebooks/
│   └── spam_detection_analysis.ipynb # Jupyter Notebook for EDA & training
│
└── assets/
    ├── project_banner.png     # Custom header banner
    ├── spam_vs_ham_count.png  # EDA Plot 1
    ├── message_length_distribution.png # EDA Plot 2
    └── word_count_distribution.png     # EDA Plot 3
```

---

## 10. Installation Steps

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd sms-spam-detection
   ```

2. **Create a virtual environment**:
   * Windows:
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * macOS or Linux:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 11. How to Train the Model
Run the model training pipeline in the terminal:
```bash
python train_model.py
```
This automatically downloads the dataset, creates the `data/` and `models/` folders, generates EDA visualizations, evaluates the models, prints the comparison table, and saves the best model.

## 12. How to Run the Streamlit Application
Launch the frontend app:
```bash
streamlit run app.py
```
This launches a browser window displaying the application (typically at `http://localhost:8501`).

## 13. Example Messages for Testing
* **Spam Message (Expected result: Spam)**:
  `Congratulations! You have won a free prize. Click the link now to claim your reward.`
* **Ham Message (Expected result: Ham)**:
  `Hi, I will reach the college by 10 AM. Please wait near the main gate.`

---

## 14. Future Improvements
* **N-grams Inclusion**: Incorporate word bigrams or trigrams in TF-IDF to capture phrase-level features.
* **Threshold Tuning**: Adjust classification probability thresholds to minimize false positives to 0.
* **Deep Learning Integration**: Compare model outputs with modern Transformer networks (e.g., DistilBERT).
* **Live Database Logging**: Connect predictions history to a SQL database for production tracking.

---

## 15. Interview Explanation and Questions

### Suggested Project Pitch
> "I developed an SMS Spam Detection System using Python, Scikit-learn, and Streamlit. I used the SMS Spam Collection Dataset containing labeled spam and ham messages. I cleaned and preprocessed the text by converting it to lowercase, removing punctuation and stopwords, and applying stemming. I converted the text into numerical features using TF-IDF. I trained and compared models such as Multinomial Naive Bayes, Logistic Regression, SVM, and Random Forest. I evaluated them using accuracy, precision, recall, and F1-score. I selected the best model based mainly on spam F1-score and saved it using Joblib. Finally, I created a Streamlit frontend where users can enter a message and receive a spam or safe prediction with a confidence score."

### Interview Q&A

#### 1. Why did you choose TF-IDF?
**Answer:** Term Frequency-Inverse Document Frequency (TF-IDF) is preferred over simple word counting because it penalizes commonly occurring words (like 'the', 'is', 'a') and highlights words that carry more unique information in classifying spam (like 'free', 'winner', 'text').

#### 2. Why is Naive Bayes suitable for text classification?
**Answer:** Naive Bayes applies Bayes' theorem under the "naive" assumption of conditional independence between features. Despite this simplification, it is highly efficient, requires less training data, and performs exceptionally well on high-dimensional text data.

#### 3. Why is accuracy not enough for spam detection?
**Answer:** The dataset is highly imbalanced (87% Ham vs 13% Spam). A dummy model predicting "Ham" for everything would achieve 87% accuracy but would be completely useless at filtering spam. F1-score and Precision are much more informative.

#### 4. What are precision and recall?
**Answer:**
* **Precision**: The proportion of predicted spam messages that are actually spam.
* **Recall**: The proportion of actual spam messages that were correctly identified.

#### 5. What is data leakage?
**Answer:** Data leakage occurs when information from outside the training dataset is used to build the model. For instance, if you fit your `TfidfVectorizer` on the entire dataset (train + test) before splitting, the model gains access to vocabulary and frequencies from the test set, leading to overly optimistic test performance.

#### 6. Why did you remove stopwords?
**Answer:** Stopwords (e.g., 'and', 'but', 'in') occur frequently in language but do not contain semantic information about whether a message is spam or safe. Removing them reduces noise and dimensionality.

#### 7. Why did you use stemming?
**Answer:** Stemming cuts words down to their root form (e.g., 'congratulations', 'congrats', and 'congratulated' map to 'congrat'). This aggregates words with identical roots, reducing vocabulary size and boosting feature density.

#### 8. What happens when a new message is entered?
**Answer:** It is fed into the same `preprocess_text` function to clean it. Next, the preprocessed string is transformed using the already fitted `tfidf_vectorizer.pkl`. Finally, the vector is passed to the loaded `spam_model.pkl` classifier.

#### 9. How did you save and load the model?
**Answer:** Using the `joblib` library, which efficiently serializes large NumPy arrays and model objects into binary files (`.pkl`) and deserializes them for real-time inference.

#### 10. How can this project be improved?
**Answer:** We could use deep learning classifiers like BERT, implement spelling corrections to bypass spam filters, or add n-grams to capture multi-word sequences.

#### 11. Why did you use Streamlit?
**Answer:** Streamlit lets you build interactive, web-based data dashboards in pure Python without writing HTML, CSS, or JS. It provides caching wrappers and handles reactive updates seamlessly.

#### 12. What is the difference between CountVectorizer and TF-IDF?
**Answer:** `CountVectorizer` counts the raw frequency of terms in a document. `TF-IDF` multiplies the term frequency by the inverse document frequency, balancing term counts with how rare the terms are across the entire dataset.

#### 13. How did you handle class imbalance?
**Answer:** We used stratified splits in `train_test_split` to maintain the 87/13 ratio in both training and test partitions. We also optimized for the Spam F1-Score rather than overall Accuracy.

#### 14. What are false positives and false negatives?
**Answer:**
* **False Positive (FP)**: Predicting safe ham messages as Spam.
* **False Negative (FN)**: Predicting malicious spam messages as Ham.

#### 15. Which is more harmful in spam detection?
**Answer:** False Positives are more harmful because users can miss critical personal or business communications when they are misrouted to the spam folder. False Negatives are minor inconveniences.

---

## Author
*   **Developer Placeholder** - [GitHub Profile](https://github.com)
