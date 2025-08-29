import pandas as pd
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def analyze_dataset(csv_path):
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Print basic info
    print(f"Total images: {len(df)}")
    print("Class distribution:")
    print(df['label'].value_counts())
    
    # Visualize class distribution
    plt.figure(figsize=(8, 5))
    df['label'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Class Distribution')
    plt.xlabel('Label (0: Non-fractured, 1: Fractured)')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.savefig('class_distribution.png')
    plt.close()
    
    # Split dataset
    train_df, test_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['label']
    )
    
    # Save splits
    train_df.to_csv('train_dataset.csv', index=False)
    test_df.to_csv('test_dataset.csv', index=True)     # dai is was aslo false hai 
    
    print(f"Training samples: {len(train_df)}")
    print(f"Testing samples: {len(test_df)}")
    
    return train_df, test_df

if __name__ == "__main__":
    csv_path = "combined_dataset.csv"  # Update with your CSV path
    train_df, test_df = analyze_dataset(csv_path)