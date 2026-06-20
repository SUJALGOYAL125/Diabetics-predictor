import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import joblib

def preprocess_data(data_path, output_dir):
    print("Preprocessing data...")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    
    # Replace 0s with NaN for specific columns where 0 is invalid
    cols_with_invalid_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_with_invalid_zeros] = df[cols_with_invalid_zeros].replace(0, np.nan)
    
    # Impute missing values with median
    for col in cols_with_invalid_zeros:
        df[col] = df[col].fillna(df[col].median())
        
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to dataframe
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    # Save processed data
    X_train_scaled.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test_scaled.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    
    # Save the scaler for inference in Flask
    joblib.dump(scaler, 'scaler.pkl')
    print("Preprocessing complete. Scaler saved as scaler.pkl")
    
if __name__ == "__main__":
    preprocess_data('data/diabetes.csv', 'data/processed')
