import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.metrics import evaluate_model

def get_dummy_data():
    """Generates synthetic product title data for the classifier."""
    data = {
        'text': [
            "Wireless Bluetooth Headphones over-ear",
            "Mens Cotton T-Shirt short sleeve",
            "Smartphone 128GB unlocked 5G",
            "Womens Running Shoes athletic",
            "4K Ultra HD Smart TV 55 inch",
            "Stainless Steel Kitchen Knife set",
            "Leather Wallet bifold for men",
            "Gaming Laptop RTX 3060 16GB RAM",
            "Yoga Mat non-slip exercise",
            "Coffee Maker programmable drip"
        ],
        'category': [
            "Electronics", "Apparel", "Electronics", "Apparel", "Electronics",
            "Home & Kitchen", "Accessories", "Electronics", "Sports", "Home & Kitchen"
        ]
    }
    return pd.DataFrame(data)

def train_and_save():
    print("Loading data...")
    df = get_dummy_data()
    
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['category'], test_size=0.3, random_state=42)
    
    # Create an NLP pipeline: TF-IDF -> Logistic Regression
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('clf', LogisticRegression(random_state=42, class_weight='balanced'))
    ])
    
    print("Training NLP pipeline...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating...")
    predictions = pipeline.predict(X_test)
    
    classes = pipeline.classes_
    evaluate_model(y_test, predictions, target_names=classes)
    
    # Save the artifact
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    artifacts_dir = os.path.join(base_dir, 'artifacts')
    os.makedirs(artifacts_dir, exist_ok=True)
    
    model_path = os.path.join(artifacts_dir, 'nlp_pipeline.joblib')
    joblib.dump(pipeline, model_path)
    print(f"Model saved successfully to {model_path}")

if __name__ == "__main__":
    train_and_save()
