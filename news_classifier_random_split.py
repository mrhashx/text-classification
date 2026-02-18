import numpy as np
import pandas as pd
import re
import string
import nltk
import os
import time  # For execution time calculation
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer  # Using Stemmer instead of Lemmatizer for better speed
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

# =================================================================
# Path Configurations
# Main data directory path
# =================================================================
MAIN_DATA_DIR = r"C:\Users\MrHASH\Desktop\datasicense\project\project2"

pd.set_option('display.max_colwidth', 100)

def download_nltk_resources():
    """
    Check for required NLTK resources
    """
    print("--- Checking NLTK Resources (Offline Mode) ---")
    try:
        nltk.data.find('corpora/stopwords')
        print("NLTK resources are available.")
    except LookupError:
        print("Warning: Stopwords not found. If the program fails, you need to download them.")
        # nltk.download('stopwords')

# --- Step 1: Local Data Loading ---
def load_local_data(main_path):
    print("1. Data Loading from Local Files (Local Loading)")
    print("-" * 50)
    
    train_dir = os.path.join(main_path, '20news-bydate-train')
    test_dir = os.path.join(main_path, '20news-bydate-test')

    # Check if directories exist
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        current_dir = os.getcwd()
        train_dir = os.path.join(current_dir, '20news-bydate-train')
        test_dir = os.path.join(current_dir, '20news-bydate-test')
        
        if not os.path.exists(train_dir):
            raise FileNotFoundError(
                f"Dataset directories not found.\n"
                f"Searched path: {main_path}\n"
                "Please ensure '20news-bydate-train' and '20news-bydate-test' folders are next to the script."
            )

    print(f"Reading training data from: {train_dir}")
    print("Note: Multiple subfolders inside this path are expected and correct.")
    t0 = time.time()
    train_data = load_files(train_dir, encoding='latin1')
    print(f"Training data loading time: {time.time() - t0:.2f} seconds")
    
    print(f"Reading testing data from: {test_dir}")
    t0 = time.time()
    test_data = load_files(test_dir, encoding='latin1')
    print(f"Testing data loading time: {time.time() - t0:.2f} seconds")

    # Combine data
    all_text = train_data.data + test_data.data
    all_target = np.concatenate([train_data.target, test_data.target])
    target_names = train_data.target_names

    df = pd.DataFrame({'text': all_text, 'target': all_target})
    
    print(f"\nTotal documents loaded: {df.shape[0]}")
    print(f"Number of classes: {len(target_names)}")
    print("-" * 50 + "\n")
    
    return df, target_names

# --- Step 2: Text Preprocessing ---
# Define global objects for speed optimization (prevents re-creation in loops)
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer() 

def preprocess_text(text):
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove numbers and punctuation (optimized)
    # Remove digits
    text = re.sub(r'\d+', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Stopwords removal and fast Stemming
    words = text.split()
    
    # Using Stemmer instead of Lemmatizer as it is faster and doesn't require WordNet
    cleaned_words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    
    return ' '.join(cleaned_words)

def apply_preprocessing(df):
    print("2. Text Preprocessing (Preprocessing)")
    print("-" * 50)
    print(f"Starting preprocessing on {len(df)} documents...")
    print("This step can be time-consuming. Please wait...")
    
    cleaned_texts = []
    total_docs = len(df)
    start_time = time.time()
    
    # Manual loop to display progress status
    for i, text in enumerate(df['text']):
        cleaned_texts.append(preprocess_text(text))
        
        # Display status every 1000 documents
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"> Processed {i + 1} of {total_docs} documents ({elapsed:.0f} seconds elapsed...)")
            
    df['clean_text'] = cleaned_texts
    
    print("Preprocessing completed.")
    print("-" * 50 + "\n")
    return df

# --- Step 3: TF-IDF Feature Extraction ---
def extract_features(df):
    print("3. TF-IDF Feature Extraction")
    print("-" * 50)
    
    # Limit max features to 5000 for efficiency and speed
    vectorizer = TfidfVectorizer(max_features=5000)
    t0 = time.time()
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['target']
    print(f"Vectorization time: {time.time() - t0:.2f} seconds")
    
    print(f"Feature matrix dimensions: {X.shape}")
    print("-" * 50 + "\n")
    
    return X, y

# --- Step 4: Classification ---
def train_and_evaluate(X, y, target_names):
    print("4. Model Training and Evaluation")
    print("-" * 50)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1), # n_jobs=-1 to use all CPU cores
        "Linear SVM": LinearSVC(dual='auto', max_iter=1000)
    }
    
    for name, model in models.items():
        print(f"--- Running {name} ---")
        t0 = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.time() - t0
        
        acc = accuracy_score(y_test, y_pred)
        print(f"Execution time: {elapsed:.2f} seconds | Accuracy: {acc:.4f}")
        # Print summary classification report
        print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
        print("." * 30)

if __name__ == "__main__":
    download_nltk_resources()
    
    try:
        # 1. Load Data
        df, target_names = load_local_data(MAIN_DATA_DIR)
        
        # 2. Preprocess Text
        df = apply_preprocessing(df)
        
        # 3. Extract Features
        X, y = extract_features(df)
        
        # 4. Train and Evaluate
        train_and_evaluate(X, y, target_names)
        
    except Exception as e:
        print(f"\n!!! Error Occurred !!!\n{e}")