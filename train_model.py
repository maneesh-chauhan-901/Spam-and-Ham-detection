"""
SMS Spam Detection System - Model Training & Evaluation
This script:
1. Loads the SMS Spam Collection dataset (with auto-download fallback).
2. Performs data cleaning and preprocessing.
3. Conducts Exploratory Data Analysis (EDA) and saves visualizations.
4. Splits the dataset into training and testing sets.
5. Performs TF-IDF Vectorization (avoiding data leakage).
6. Trains and evaluates Multinomial Naive Bayes, Logistic Regression, SVM, and Random Forest.
7. Saves the best model and the vectorizer.
"""

import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import nltk

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Import preprocessing function
from preprocessing import preprocess_text

# Set style for plots
plt.style.use('ggplot')

# Dataset configuration
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "spam.csv")
DATA_URL = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"

# Models and assets configuration
MODELS_DIR = "models"
ASSETS_DIR = "assets"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

def download_dataset():
    """Downloads the dataset if not present locally."""
    if not os.path.exists(DATA_FILE):
        print(f"Dataset not found at {DATA_FILE}. Downloading from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
            print("Dataset downloaded successfully.")
        except Exception as e:
            raise FileNotFoundError(f"Failed to download dataset: {e}. Please place the dataset at {DATA_FILE} manually.")

def load_and_clean_data():
    """Loads the dataset, handles encodings, renames columns, and cleans the data."""
    download_dataset()
    
    try:
        df = pd.read_csv(DATA_FILE, encoding="latin-1")
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at {DATA_FILE}.")
    except Exception as e:
        raise RuntimeError(f"Error loading dataset: {e}")
        
    print(f"Initial Dataset Shape: {df.shape}")
    print("Initial Column Names:", df.columns.tolist())
    
    # 1. Keep only v1 and v2, drop extra unnamed columns
    # We locate v1 and v2 dynamically or keep columns index 0 and 1
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']]
    else:
        df = df.iloc[:, [0, 1]]
        
    # 2. Rename columns
    df.columns = ['label', 'message']
    
    # Check data types, nulls
    print("Null values count:\n", df.isnull().sum())
    
    # 3. Drop null values
    df.dropna(subset=['message', 'label'], inplace=True)
    
    # Check duplicate values
    duplicates_count = df.duplicated().sum()
    print(f"Number of duplicate messages: {duplicates_count}")
    
    # 4. Remove duplicate messages
    df.drop_duplicates(keep='first', inplace=True)
    
    # 5. Convert labels: ham -> 0, spam -> 1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    if df['label'].isnull().any():
        raise ValueError("Invalid labels found in the dataset. Expected 'ham' or 'spam'.")
        
    # 6. Reset index
    df.reset_index(drop=True, inplace=True)
    
    print(f"Cleaned Dataset Shape: {df.shape}")
    print("Class Distribution:\n", df['label'].value_counts(normalize=True))
    
    return df

def perform_eda(df):
    """Calculates message stats and creates/saves EDA plots."""
    print("\n--- Performing Exploratory Data Analysis ---")
    
    # Check if nltk punkt is ready
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        
    # Create character, word, and sentence counts
    df['num_characters'] = df['message'].apply(len)
    df['num_words'] = df['message'].apply(lambda x: len(nltk.word_tokenize(x)) if isinstance(x, str) else 0)
    df['num_sentences'] = df['message'].apply(lambda x: len(nltk.sent_tokenize(x)) if isinstance(x, str) else 0)
    
    # Descriptive statistics
    print("\nDescriptive statistics for Ham (0) and Spam (1) messages:")
    print(df.groupby('label')[['num_characters', 'num_words', 'num_sentences']].mean())
    
    # 1. Spam vs Ham Count Plot
    plt.figure(figsize=(6, 5))
    counts = df['label'].value_counts()
    bars = plt.bar(['Ham (Safe)', 'Spam'], counts.values, color=['#4CAF50', '#F44336'])
    plt.title('Distribution of Spam vs Ham Messages', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Count', fontsize=12)
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height, f'{height:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "spam_vs_ham_count.png"), dpi=300)
    plt.close()
    
    # 2. Message Length Distribution Plot
    plt.figure(figsize=(10, 5))
    plt.hist(df[df['label'] == 0]['num_characters'], bins=50, alpha=0.7, label='Ham', color='#4CAF50', density=True)
    plt.hist(df[df['label'] == 1]['num_characters'], bins=50, alpha=0.7, label='Spam', color='#F44336', density=True)
    plt.title('Distribution of Message Character Length (Density)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Number of Characters', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.xlim(0, 300) # limit x-axis to show details clearly
    plt.legend(loc='upper right', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "message_length_distribution.png"), dpi=300)
    plt.close()

    # 3. Word Count Distribution Plot
    plt.figure(figsize=(10, 5))
    plt.hist(df[df['label'] == 0]['num_words'], bins=50, alpha=0.7, label='Ham', color='#4CAF50', density=True)
    plt.hist(df[df['label'] == 1]['num_words'], bins=50, alpha=0.7, label='Spam', color='#F44336', density=True)
    plt.title('Distribution of Message Word Count (Density)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Number of Words', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.xlim(0, 80) # limit x-axis to show details clearly
    plt.legend(loc='upper right', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "word_count_distribution.png"), dpi=300)
    plt.close()
    
    print(f"EDA plots saved to {ASSETS_DIR}/ directory.")
    return df

def train_and_evaluate(df):
    """Preprocesses data, extracts features, trains multiple models using cross-validation hyperparameter tuning, and saves the best one."""
    print("\n--- Preprocessing Text (This may take a minute) ---")
    df['processed_message'] = df['message'].apply(preprocess_text)
    
    # Drop rows where processed message is empty (e.g. only contains punctuation or stopwords)
    df = df[df['processed_message'].str.strip() != '']
    df.reset_index(drop=True, inplace=True)
    
    # Features and Labels
    X_text = df['processed_message']
    y = df['label']
    
    # Train-test split (stratified)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train_text)}")
    print(f"Testing set size: {len(X_test_text)}")
    
    # Feature Extraction (TF-IDF Vectorizer fitted only on training data)
    print("\n--- Feature Extraction (TF-IDF) ---")
    vectorizer = TfidfVectorizer(max_features=5000, lowercase=True, stop_words="english")
    
    # Fit vectorizer on training text and transform
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    # Define models
    base_models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }
    
    # Define hyperparameter grids for tuning using Cross-Validation
    param_grids = {
        "Multinomial Naive Bayes": {
            "alpha": [0.01, 0.1, 0.5, 1.0]
        },
        "Logistic Regression": {
            "C": [0.1, 1.0, 10.0],
            "solver": ['liblinear', 'lbfgs']
        },
        "Support Vector Machine": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ['linear', 'rbf']
        },
        "Random Forest": {
            "n_estimators": [50, 100, 150],
            "max_depth": [None, 10, 20]
        }
    }
    
    results = []
    best_tuned_models = {}
    
    print("\n--- Training and Evaluating Models with 5-Fold Cross-Validation ---")
    for name, model in base_models.items():
        print(f"\nTuning and Training {name}...")
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grids[name],
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=0
        )
        
        # Fit GridSearchCV (uses Stratified K-Fold CV under the hood)
        grid_search.fit(X_train, y_train)
        
        # Best model from grid search
        best_estimator = grid_search.best_estimator_
        best_tuned_models[name] = best_estimator
        
        cv_score = grid_search.best_score_
        print(f"Best CV F1-Score: {cv_score:.4f} with parameters: {grid_search.best_params_}")
        
        # Predict on test data using the best estimator
        y_pred = best_estimator.predict(X_test)
        
        # Calculate test metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        
        print(f"Test Results for {name}:")
        print(f"Accuracy:         {acc:.4f}")
        print(f"Precision (Spam): {prec:.4f}")
        print(f"Recall (Spam):    {rec:.4f}")
        print(f"F1-Score (Spam):  {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "Best Params": str(grid_search.best_params_)
        })
        
    # Create comparison dataframe sorted by Spam F1 Score
    comparison_df = pd.DataFrame(results)
    comparison_df.sort_values(by="F1 Score", ascending=False, inplace=True)
    comparison_df.reset_index(drop=True, inplace=True)
    
    print("\n--- Model Comparison Table (Sorted by Spam F1-Score) ---")
    print(comparison_df.to_string(index=False))
    
    # Save comparison table to CSV for reference
    comparison_df.to_csv(os.path.join(ASSETS_DIR, "model_comparison.csv"), index=False)
    
    # Select best model based on F1 Score
    best_model_name = comparison_df.iloc[0]['Model']
    best_model = best_tuned_models[best_model_name]
    print(f"\nBest Model Selected: {best_model_name} with F1-Score of {comparison_df.iloc[0]['F1 Score']:.4f}")
    
    # Save models
    model_path = os.path.join(MODELS_DIR, "spam_model.pkl")
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    
    # Attach model metadata for reference
    best_model.metadata = {
        'model_name': best_model_name,
        'metrics': comparison_df.iloc[0].to_dict()
    }
    
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    
    print(f"Saved best model to {model_path}")
    print(f"Saved vectorizer to {vectorizer_path}")
    
    return comparison_df

if __name__ == "__main__":
    df = load_and_clean_data()
    df = perform_eda(df)
    train_and_evaluate(df)
