import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

class CustomerSegmentation:
    def __init__(self, n_clusters=5):
        """
        Initialize the CustomerSegmentation class.
        
        Parameters:
        n_clusters (int): Number of clusters to form (default: 5)
        """
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        # Features from Mall_Customers.csv
        self.features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
        self.categorical_features = ['Gender']
        self.label_encoders = {}
    
    def load_data(self, filepath):
        """
        Load customer data from CSV file.
        
        Parameters:
        filepath (str): Path to the CSV file
        
        Returns:
        pandas.DataFrame: Loaded customer data
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
            
        df = pd.read_csv(filepath)
        
        # Encode categorical features
        for col in self.categorical_features:
            if col in df.columns:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col])
        
        return df
    
    def preprocess_data(self, df):
        """
        Preprocess the data for clustering.
        
        Parameters:
        df (pandas.DataFrame): Input data
        
        Returns:
        numpy.ndarray: Scaled features
        """
        # Select features and scale them
        X = df[self.features].copy()
        
        # Handle any missing values (if any)
        X = X.fillna(X.median())
        
        # Scale the features
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled
    
    def find_optimal_clusters(self, X_scaled, max_clusters=10):
        """
        Find the optimal number of clusters using the elbow method and silhouette score.
        
        Parameters:
        X_scaled (numpy.ndarray): Scaled feature matrix
        max_clusters (int): Maximum number of clusters to try
        """
        # Elbow method
        inertia = []
        silhouette_scores = []
        K = range(2, max_clusters + 1)
        
        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertia.append(kmeans.inertia_)
            
            if k > 1:  # Silhouette score requires at least 2 clusters
                score = silhouette_score(X_scaled, kmeans.labels_)
                silhouette_scores.append(score)
        
        # Plot elbow curve
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(K, inertia, 'bx-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method For Optimal k')
        
        # Plot silhouette scores
        plt.subplot(1, 2, 2)
        plt.plot(range(2, max_clusters + 1), silhouette_scores, 'rx-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Score For Optimal k')
        
        plt.tight_layout()
        plt.show()
        
        return K[np.argmax(silhouette_scores) + 1]  # +1 because we started from k=2
    
    def fit(self, df, n_clusters=None):
        """
        Fit the K-means model to the data.
        
        Parameters:
        df (pandas.DataFrame): Input data
        n_clusters (int, optional): Number of clusters. If None, optimal number will be found.
        """
        if n_clusters is None:
            X_scaled = self.preprocess_data(df)
            n_clusters = self.find_optimal_clusters(X_scaled)
            self.n_clusters = n_clusters
            self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        
        X_scaled = self.preprocess_data(df)
        self.kmeans.fit(X_scaled)
        
        # Add cluster labels to the original dataframe
        df['cluster'] = self.kmeans.labels_
        return df
    
    def visualize_clusters(self, df):
        """
        Visualize the clusters in 2D and 3D.
        
        Parameters:
        df (pandas.DataFrame): Data with cluster labels
        """
        # 2D Visualization
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Total Spent vs Purchase Frequency
        plt.subplot(1, 3, 1)
        sns.scatterplot(data=df, x='total_spent', y='purchase_frequency', 
                        hue='cluster', palette='viridis', alpha=0.7)
        plt.title('Total Spent vs Purchase Frequency')
        plt.xlabel('Total Amount Spent ($)')
        plt.ylabel('Purchase Frequency (times)')
        
        # Plot 2: Total Spent vs Average Order Value
        plt.subplot(1, 3, 2)
        sns.scatterplot(data=df, x='total_spent', y='avg_order_value', 
                        hue='cluster', palette='viridis', alpha=0.7)
        plt.title('Total Spent vs Average Order Value')
        plt.xlabel('Total Amount Spent ($)')
        plt.ylabel('Average Order Value ($)')
        
        # Plot 3: Purchase Frequency vs Average Order Value
        plt.subplot(1, 3, 3)
        sns.scatterplot(data=df, x='purchase_frequency', y='avg_order_value', 
                        hue='cluster', palette='viridis', alpha=0.7)
        plt.title('Purchase Frequency vs Average Order Value')
        plt.xlabel('Purchase Frequency (times)')
        plt.ylabel('Average Order Value ($)')
        
        plt.tight_layout()
        
        # 3D Visualization
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(df['total_spent'], 
                            df['purchase_frequency'], 
                            df['avg_order_value'], 
                            c=df['cluster'], 
                            cmap='viridis',
                            alpha=0.7)
        
        ax.set_xlabel('Total Spent ($)')
        ax.set_ylabel('Purchase Frequency')
        ax.set_zlabel('Average Order Value ($)')
        ax.set_title('3D Cluster Visualization')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, pad=0.1)
        cbar.set_label('Cluster')
        
        plt.tight_layout()
        plt.show()
    
    def analyze_clusters(self, df):
        """
        Analyze and print cluster statistics.
        
        Parameters:
        df (pandas.DataFrame): Data with cluster labels
        """
        # Calculate cluster statistics
        cluster_stats = df.groupby('cluster').agg({
            'Age': ['count', 'mean', 'std', 'min', 'max'],
            'Annual Income (k$)': ['mean', 'std', 'min', 'max'],
            'Spending Score (1-100)': ['mean', 'std', 'min', 'max']
        })
        
        print("\nCluster Statistics:")
        print("-" * 50)
        print(cluster_stats.round(2))
        
        # Print cluster characteristics
        print("\nCustomer Segments Analysis:")
        print("-" * 50)
        
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == cluster_id]
            size = len(cluster_data)
            
            # Calculate average metrics for this cluster
            avg_age = cluster_data['Age'].mean()
            avg_income = cluster_data['Annual Income (k$)'].mean()
            avg_spending = cluster_data['Spending Score (1-100)'].mean()
            
            # Determine cluster type based on metrics
            if avg_income > df['Annual Income (k$)'].quantile(0.75) and avg_spending > df['Spending Score (1-100)'].quantile(0.75):
                segment_type = "High-Value High-Spenders"
            elif avg_income > df['Annual Income (k$)'].quantile(0.75) and avg_spending < df['Spending Score (1-100)'].quantile(0.25):
                segment_type = "High-Income Low-Spenders"
            elif avg_age < 30 and avg_spending > df['Spending Score (1-100)'].quantile(0.75):
                segment_type = "Young Big Spenders"
            elif avg_age > 50 and avg_income < df['Annual Income (k$)'].quantile(0.25):
                segment_type = "Seniors with Limited Budget"
            else:
                segment_type = "Average Customers"
            
            print(f"\nSegment {cluster_id} - {segment_type} ({size} customers, {size/len(df)*100:.1f}%)")
            print(f"- Average Age: {avg_age:.1f} years")
            print(f"- Average Annual Income: ${avg_income:,.0f}k")
            print(f"- Average Spending Score: {avg_spending:.1f}/100")
            
            # Additional insights
            if 'Gender' in df.columns:
                gender_dist = cluster_data['Gender'].value_counts(normalize=True) * 100
                if len(gender_dist) > 0:
                    print(f"- Gender Distribution: {gender_dist.idxmax()} {gender_dist.max():.1f}%")

def main():
    try:
        # Initialize the customer segmentation
        segmentation = CustomerSegmentation()
        
        # Define the input file path
        download_dir = os.path.expanduser("~/Downloads")
        data_file = os.path.join(download_dir, "Mall_Customers.csv")
        
        print(f"Loading customer data from {data_file}...")
        
        # Check if file exists
        if not os.path.exists(data_file):
            raise FileNotFoundError(f"File not found: {data_file}")
        
        # Load the data
        customer_data = pd.read_csv(data_file)
        print(f"Successfully loaded {len(customer_data)} customer records")
        
        # Encode gender column
        le = LabelEncoder()
        customer_data['Gender_encoded'] = le.fit_transform(customer_data['Gender'])
        
        # Select features for clustering
        features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
        X = customer_data[features]
        
        # Scale the features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Determine optimal number of clusters (optional)
        # Uncomment to use elbow method
        # optimal_clusters = segmentation.find_optimal_clusters(X_scaled)
        # print(f"\nOptimal number of clusters: {optimal_clusters}")
        # n_clusters = optimal_clusters
        
        # Or use a fixed number of clusters (5 is commonly used for this dataset)
        n_clusters = 5
        
        # Perform K-means clustering
        print(f"\nPerforming K-means clustering with {n_clusters} clusters...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        customer_data['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # Visualize the clusters
        print("\nVisualizing clusters...")
        
        # 2D Visualization: Annual Income vs Spending Score
        plt.figure(figsize=(12, 6))
        sns.scatterplot(data=customer_data, x='Annual Income (k$)', 
                        y='Spending Score (1-100)', hue='Cluster', 
                        palette='viridis', s=80, alpha=0.7)
        plt.title('Customer Segments: Annual Income vs Spending Score')
        plt.show()
        
        # 3D Visualization
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            customer_data['Age'],
            customer_data['Annual Income (k$)'],
            customer_data['Spending Score (1-100)'],
            c=customer_data['Cluster'],
            cmap='viridis',
            s=60,
            alpha=0.8,
            edgecolor='k',
            linewidth=0.5
        )
        
        ax.set_xlabel('Age')
        ax.set_ylabel('Annual Income (k$)')
        ax.set_zlabel('Spending Score (1-100)')
        ax.set_title('3D Customer Segmentation')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, pad=0.1)
        cbar.set_label('Cluster')
        
        plt.tight_layout()
        plt.show()
        
        # Print cluster statistics
        print("\nCluster Statistics:")
        print("-" * 50)
        cluster_stats = customer_data.groupby('Cluster').agg({
            'Age': ['count', 'mean', 'std', 'min', 'max'],
            'Annual Income (k$)': ['mean', 'std', 'min', 'max'],
            'Spending Score (1-100)': ['mean', 'std', 'min', 'max'],
            'Gender': lambda x: x.mode()[0]  # Most common gender in cluster
        }).round(2)
        
        print(cluster_stats)
        
        # Save the results
        output_file = 'customer_segments.csv'
        customer_data.to_csv(output_file, index=False)
        print(f"\nClustered data saved to {output_file}")
        
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
