import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set style for better visualizations
plt.style.use('seaborn')
sns.set_palette('viridis')

def main():
    try:
        # Define the input file path
        data_file = os.path.join(os.path.expanduser('~'), 'Downloads', 'Mall_Customers.csv')
        print(f"Loading customer data from {data_file}...")
        
        # Check if file exists
        if not os.path.exists(data_file):
            raise FileNotFoundError(f"File not found: {data_file}")
        
        # Load the data
        df = pd.read_csv(data_file)
        print(f"Successfully loaded {len(df)} customer records")
        
        # Select features for clustering
        features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
        X = df[features]
        
        # Scale the features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform K-means clustering with 5 clusters (common for this dataset)
        n_clusters = 5
        print(f"\nPerforming K-means clustering with {n_clusters} clusters...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # 1. Plot: Annual Income vs Spending Score
        plt.figure(figsize=(12, 6))
        sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', 
                       hue='Cluster', palette='viridis', s=80, alpha=0.7)
        plt.title('Customer Segments: Annual Income vs Spending Score')
        plt.show()
        
        # 2. Plot: Age vs Spending Score
        plt.figure(figsize=(12, 6))
        sns.scatterplot(data=df, x='Age', y='Spending Score (1-100)', 
                       hue='Cluster', palette='viridis', s=80, alpha=0.7)
        plt.title('Customer Segments: Age vs Spending Score')
        plt.show()
        
        # 3. Plot: Age vs Annual Income
        plt.figure(figsize=(12, 6))
        sns.scatterplot(data=df, x='Age', y='Annual Income (k$)', 
                       hue='Cluster', palette='viridis', s=80, alpha=0.7)
        plt.title('Customer Segments: Age vs Annual Income')
        plt.show()
        
        # Print cluster statistics
        print("\nCluster Statistics:")
        print("-" * 60)
        cluster_stats = df.groupby('Cluster').agg({
            'Age': ['count', 'mean', 'min', 'max'],
            'Annual Income (k$)': ['mean', 'min', 'max'],
            'Spending Score (1-100)': ['mean', 'min', 'max'],
            'Gender': lambda x: x.mode()[0]  # Most common gender in cluster
        }).round(2)
        
        print(cluster_stats)
        
        # Save the results
        output_file = 'customer_segments.csv'
        df.to_csv(output_file, index=False)
        print(f"\nClustered data saved to {output_file}")
        
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
