from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="Product Category Classifier API")

# Load model pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')
MODEL_PATH = os.path.join(ARTIFACTS_DIR, 'nlp_pipeline.joblib')

# Wait to load until requested if models don't exist yet
def get_model():
    return joblib.load(MODEL_PATH)

class TextRequest(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "online", "description": "NLP Text Classifier for Product Categories"}

@app.post("/classify")
def classify_text(req: TextRequest):
    model = get_model()
    
    # Predict category
    prediction = model.predict([req.text])[0]
    
    # Predict probabilities
    proba = model.predict_proba([req.text])[0]
    classes = model.classes_
    
    # Create a dictionary of all class probabilities
    confidence_scores = {str(c): float(p) for c, p in zip(classes, proba)}
    
    return {
        "text": req.text,
        "predicted_category": prediction,
        "confidence_scores": confidence_scores
    }
