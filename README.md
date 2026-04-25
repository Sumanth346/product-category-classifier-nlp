# Product Category Classifier (NLP)

## Problem Statement
E-commerce platforms need to automatically categorize incoming products based on their titles or descriptions to improve search and user experience.

## Solution
Built an NLP text classification pipeline using TF-IDF and Logistic Regression. The model is packaged into a production-ready REST API using FastAPI.

## Architecture
Raw Text → TF-IDF Vectorizer → Logistic Regression → FastAPI Inference Endpoint

## Tech Stack
- Python
- Scikit-Learn (TF-IDF, Logistic Regression)
- FastAPI & Uvicorn
- Pandas

## Evaluation Metrics
The model is evaluated using comprehensive metrics (Precision, Recall, F1-Score) to ensure reliable classification performance across all product categories.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python -m model.train_nlp
   ```
3. Start the API server:
   ```bash
   uvicorn app:app --reload
   ```
4. Access the API at: `http://localhost:8000/docs` to test it interactively.
