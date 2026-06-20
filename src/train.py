import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json

def train_model():
    print("Training XGBoost Model...")
    
    # Load processed data
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()
    
    # Initialize and train model
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Evaluation
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    conf_mx = confusion_matrix(y_test, y_pred).tolist()
    
    print(f"Accuracy: {acc:.4f}")
    
    # Save metrics
    metrics = {
        'accuracy': acc,
        'classification_report': report,
        'confusion_matrix': conf_mx
    }
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Save the model
    joblib.dump(model, 'model.pkl')
    print("Model trained and saved as model.pkl")

if __name__ == "__main__":
    train_model()
