import numpy as np
import pandas as pd
import re
import string
import nltk
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


MAIN_DATA_DIR = r"C:\Users\MrHASH\Desktop\datasicense\project\project2"


sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def download_nltk_resources():
    print("--- Checking NLTK Resources (Offline Mode) ---")
    try:
        nltk.data.find('corpora/stopwords')
        print("NLTK resources are available.")
    except LookupError:
        print("Warning: Stopwords not found.")

def load_data_with_progress(container_path):
    data = []
    target = []
    target_names = []
    
    if not os.path.exists(container_path):
        return [], [], []

    folders = [f for f in sorted(os.listdir(container_path)) if os.path.isdir(os.path.join(container_path, f))]
    target_names = folders
    
    total_files_loaded = 0
    print(f"Starting to read files from: {os.path.basename(container_path)}")
    
    for label_id, folder_name in enumerate(folders):
        folder_path = os.path.join(container_path, folder_name)
        files = os.listdir(folder_path)
        
        if label_id % 5 == 0:
            print(f"    > Reading category '{folder_name}'...")
        
        for fname in files:
            file_path = os.path.join(folder_path, fname)
            try:
                with open(file_path, 'r', encoding='latin1') as f:
                    content = f.read()
                    data.append(content)
                    target.append(label_id)
                    total_files_loaded += 1
            except Exception:
                continue
                
    print(f"    [Completed] Total of {total_files_loaded} files loaded.\n")
    return data, np.array(target), target_names

# =================================================================
# Step 1: Loading and Initial Exploratory Analysis (EDA) + Plots
# =================================================================
def load_local_data(main_path):
    print("1. Data Loading and Exploratory Data Analysis (EDA)")
    print("-" * 50)
    
    train_dir = os.path.join(main_path, '20news-bydate-train')
    test_dir = os.path.join(main_path, '20news-bydate-test')

    if not os.path.exists(train_dir):
        current_dir = os.getcwd()
        train_dir = os.path.join(current_dir, '20news-bydate-train')
        test_dir = os.path.join(current_dir, '20news-bydate-test')
        if not os.path.exists(train_dir):
             raise FileNotFoundError(f"Dataset directories not found.")

    train_data, train_target, target_names = load_data_with_progress(train_dir)
    test_data, test_target, _ = load_data_with_progress(test_dir)

    df_train = pd.DataFrame({'text': train_data, 'target': train_target})
    df_test = pd.DataFrame({'text': test_data, 'target': test_target})
    
    df_train['target_name'] = df_train['target'].apply(lambda x: target_names[x])
    
    df_train['word_count'] = df_train['text'].apply(lambda x: len(str(x).split()))
    df_test['word_count'] = df_test['text'].apply(lambda x: len(str(x).split()))

    print(f"Number of Training Documents (Train): {df_train.shape[0]}")
    print(f"Number of Testing Documents (Test): {df_test.shape[0]}")
    print(f"Average word count in training data: {df_train['word_count'].mean():.2f}")
    
  
    plt.figure(figsize=(12, 6))
    sns.countplot(y=df_train['target_name'], order=df_train['target_name'].value_counts().index, hue=df_train['target_name'], palette='viridis', legend=False)
    plt.title('Training Data Distribution per Topic') 
    plt.xlabel('Number of Documents') 
    plt.ylabel('Topic') 
    plt.tight_layout()
    plt.show()

 
    plt.figure(figsize=(10, 5))
    sns.histplot(df_train[df_train['word_count'] < 1000]['word_count'], bins=50, kde=True, color='blue', label='Train')
    sns.histplot(df_test[df_test['word_count'] < 1000]['word_count'], bins=50, kde=True, color='orange', label='Test', alpha=0.5)
    plt.title('Document Length Distribution (Train vs Test)') 
    plt.xlabel('Word Count') 
    plt.ylabel('Number of Documents') 
    plt.legend()
    plt.show()

    return df_train, df_test, target_names

# =================================================================
# Step 2: Preprocessing + Plots
# =================================================================
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    cleaned_words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return ' '.join(cleaned_words)

def apply_preprocessing(df_train, df_test):
    print("2. Text Preprocessing and Word Analysis")
    print("-" * 50)
    
    print("Cleaning training texts...")
    start_time = time.time()
    df_train['clean_text'] = df_train['text'].apply(preprocess_text)
    print(f"Preprocessing time for training data: {time.time() - start_time:.2f} seconds")
    
    print("Cleaning testing texts...")
    df_test['clean_text'] = df_test['text'].apply(preprocess_text)
    
    df_train['clean_word_count'] = df_train['clean_text'].apply(lambda x: len(str(x).split()))

    # --- Plot 3: Document Length Comparison Before and After Preprocessing ---
    plt.figure(figsize=(10, 5))
    sns.kdeplot(df_train[df_train['word_count'] < 1000]['word_count'], label='Original Length', fill=True, color='red')
    sns.kdeplot(df_train[df_train['clean_word_count'] < 1000]['clean_word_count'], label='Cleaned Length', fill=True, color='green')
    plt.title('Effect of Preprocessing on Document Length (Training Data)') 
    plt.xlabel('Word Count') 
    plt.legend()
    plt.show()

    return df_train, df_test

# =================================================================
# Step 3: TF-IDF Feature Extraction + Plots
# =================================================================
def extract_features(df_train, df_test):
    print("3. TF-IDF Feature Extraction (Fit on Train, Transform on Test)")
    print("-" * 50)
    
    print("   > Parameters: N-grams=(1,2), Max Features=20000, Sublinear TF=True")
    
    vectorizer = TfidfVectorizer(
        max_features=20000, 
        ngram_range=(1, 2), 
        min_df=3, 
        sublinear_tf=True
    )
    
    print("Building TF-IDF matrix from training data...")
    X_train = vectorizer.fit_transform(df_train['clean_text'])
    y_train = df_train['target']
    
    print("Transforming testing data into vectors...")
    X_test = vectorizer.transform(df_test['clean_text'])
    y_test = df_test['target']
    
  
    print("Analyzing top keywords...")
    sum_tfidf = X_train.sum(axis=0)
    words_freq = [(word, sum_tfidf[0, idx]) for word, idx in vectorizer.vocabulary_.items()]
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)[:20]
    
    top_words_df = pd.DataFrame(words_freq, columns=['Word', 'TF-IDF Sum'])
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='TF-IDF Sum', y='Word', hue='Word', data=top_words_df, palette='magma', legend=False)
    plt.title('Top 20 Keywords in Training Data (Based on TF-IDF Sum)') 
    plt.show()
    
    return X_train, y_train, X_test, y_test

# =================================================================
# Step 4: Classification and Evaluation + Plots
# =================================================================
def plot_confusion_matrix_custom(y_true, y_pred, classes, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, annot_kws={'size': 9})
    plt.title(f'Confusion Matrix: {title}') 
    plt.ylabel('Actual (Test Data)') 
    plt.xlabel('Predicted') 
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

def train_and_evaluate(X_train, y_train, X_test, y_test, target_names):
    print("4. Model Training and Evaluation on Separate Test Data")
    print("-" * 50)
    
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.01),
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "Linear SVM": LinearSVC(dual='auto', max_iter=1000, C=1.0)
    }
    
  
    results = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-Score': []}
    
    for name, model in models.items():
        print(f"> Training model {name}...")
        model.fit(X_train, y_train)
        
        print(f"  Testing model {name} on test data...")
        y_pred = model.predict(X_test)
        
    
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results['Model'].append(name)
        results['Accuracy'].append(acc)
        results['Precision'].append(prec)
        results['Recall'].append(rec)
        results['F1-Score'].append(f1)
        
        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        
    
        if name == "Linear SVM": 
            plot_confusion_matrix_custom(y_test, y_pred, target_names, name)

  
    results_df = pd.DataFrame(results)
    results_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted, palette='viridis')
    plt.title('Model Evaluation Metrics Comparison') 
    plt.ylim(0, 1.05)
    plt.ylabel('Score')
    plt.legend(loc='lower right', title='Metric')
    
 
    for container in plt.gca().containers:
        plt.gca().bar_label(container, fmt='%.2f', padding=3, size=9)
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    download_nltk_resources()
    try:
        df_train, df_test, target_names = load_local_data(MAIN_DATA_DIR)
        df_train, df_test = apply_preprocessing(df_train, df_test)
        X_train, y_train, X_test, y_test = extract_features(df_train, df_test)
        train_and_evaluate(X_train, y_train, X_test, y_test, target_names)
        
    except Exception as e:
        print(f"\n!!! Error Occurred !!!\n{e}")