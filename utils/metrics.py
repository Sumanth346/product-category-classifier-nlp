from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

def evaluate_model(y_true, y_pred, target_names=None):
    """Calculates and prints model evaluation metrics."""
    print("Evaluating Model Performance...\n")
    
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}\n")
    
    print("Detailed Classification Report:")
    print(classification_report(y_true, y_pred, labels=target_names, zero_division=0))
    
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
