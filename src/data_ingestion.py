import os
import requests
import pandas as pd

def download_data(url, save_path):
    print(f"Downloading data from {url}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open(save_path, 'wb') as f:
            f.write(response.content)
        print(f"Data saved to {save_path}")
    else:
        print(f"Failed to download data. HTTP Status: {response.status_code}")

if __name__ == "__main__":
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    
    # URL to the raw Pima Indians Diabetes Database
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    data_path = 'data/diabetes.csv'
    
    download_data(url, data_path)
    
    # The raw dataset doesn't have headers, so let's add them
    columns = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ]
    df = pd.read_csv(data_path, names=columns)
    df.to_csv(data_path, index=False)
    print("Added headers to the dataset.")
    print(df.head())
