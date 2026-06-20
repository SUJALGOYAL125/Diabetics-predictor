import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(data_path, output_dir):
    print("Performing Exploratory Data Analysis...")
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(data_path)
    
    # 1. Basic Stats
    stats = df.describe()
    stats.to_csv(os.path.join(output_dir, 'basic_stats.csv'))
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()
    
    # 3. Class Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Outcome', data=df, palette='Set2')
    plt.title('Class Distribution (0: No Diabetes, 1: Diabetes)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'))
    plt.close()
    
    print(f"EDA complete. Visualizations saved to {output_dir}")

if __name__ == "__main__":
    perform_eda('data/diabetes.csv', 'output/eda')
