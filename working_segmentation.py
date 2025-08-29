import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

def load_data():
    """Load and return the customer data."""
    try:
        # Try to find the file in the current directory
        file_path = 'Mall_Customers.csv'
        if not os.path.exists(file_path):
            # If not found, try the Downloads folder
            file_path = os.path.join(os.path.expanduser('~'), 'Downloads', 'Mall_Customers.csv')
        
        print(f"Loading data from: {file_path}")
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {len(df)} customer records")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def prepare_features(df):
    """Prepare features for clustering."""
    # Select features for clustering
    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features].copy()
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, features

def find_optimal_clusters(X, max_clusters=10):
    """Find the optimal number of clusters using the elbow method."""
    wcss = []
    for i in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    # Plot the elbow curve
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, max_clusters + 1), wcss, 'bo-')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
    plt.grid(True)
    plt.show()

def perform_clustering(df, n_clusters=5):
    """Perform K-means clustering and return the dataframe with cluster labels."""
    X_scaled, features = prepare_features(df)
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    return df, kmeans

def visualize_clusters(df, x_col, y_col):
    """Visualize the clusters."""
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=df, x=x_col, y=y_col, 
                   hue='Cluster', palette='viridis', 
                   s=80, alpha=0.7, edgecolor='k')
    plt.title(f'Customer Segments: {x_col} vs {y_col}')
    plt.grid(True)
    plt.show()

def analyze_clusters(df):
    """Print cluster statistics."""
    print("\nCluster Statistics:")
    print("-" * 60)
    
    # Basic statistics
    cluster_stats = df.groupby('Cluster').agg({
        'Age': ['count', 'mean', 'min', 'max'],
        'Annual Income (k$)': ['mean', 'min', 'max'],
        'Spending Score (1-100)': ['mean', 'min', 'max'],
        'Gender': lambda x: x.mode()[0]  # Most common gender in cluster
    }).round(2)
    
    print(cluster_stats)
    
    # Print segment descriptions
    print("\nSegment Descriptions:")
    print("-" * 60)
    
    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster]
        size = len(cluster_data)
        
        # Calculate metrics
        avg_income = cluster_data['Annual Income (k$)'].mean()
        avg_spending = cluster_data['Spending Score (1-100)'].mean()
        avg_age = cluster_data['Age'].mean()
        
        # Determine segment type
        if avg_income > df['Annual Income (k$)'].quantile(0.75):
            if avg_spending > df['Spending Score (1-100)'].quantile(0.75):
                segment = "High Income, High Spending"
            else:
                segment = "High Income, Low Spending"
        else:
            if avg_spending > df['Spending Score (1-100)'].quantile(0.75):
                segment = "Low Income, High Spending"
            else:
                segment = "Low Income, Low Spending"
        
        print(f"\nSegment {cluster} - {segment} ({size} customers, {size/len(df)*100:.1f}%)")
        print(f"- Average Age: {avg_age:.1f} years")
        print(f"- Average Annual Income: ${avg_income:,.0f}k")
        print(f"- Average Spending Score: {avg_spending:.1f}/100")

def main():
    # Load the data
    df = load_data()
    if df is None:
        print("Failed to load data. Please check the file path and try again.")
        return
    
    # Prepare features
    X_scaled, features = prepare_features(df)
    
    # Find optimal number of clusters (uncomment to use)
    # find_optimal_clusters(X_scaled)
    
    # Perform clustering with 5 clusters (optimal for this dataset)
    n_clusters = 5
    print(f"\nPerforming K-means clustering with {n_clusters} clusters...")
    df, kmeans = perform_clustering(df, n_clusters)
    
    # Visualize the clusters
    print("\nVisualizing clusters...")
    visualize_clusters(df, 'Annual Income (k$)', 'Spending Score (1-100)')
    visualize_clusters(df, 'Age', 'Spending Score (1-100)')
    visualize_clusters(df, 'Age', 'Annual Income (k$)')
    
    # Analyze and print cluster statistics
    analyze_clusters(df)
    
    # Save the results
    output_file = 'customer_segments.csv'
    df.to_csv(output_file, index=False)
    print(f"\nClustered data saved to {output_file}")

if __name__ == "__main__":
    main()
