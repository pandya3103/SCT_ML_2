import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import random

class RetailCustomerSegmentation:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        
    def generate_sample_data(self, n_customers=200, n_products=10, max_transactions=50):
        """Generate sample retail transaction data."""
        np.random.seed(42)
        
        # Generate customer IDs
        customer_ids = [f'CUST{1000 + i}' for i in range(n_customers)]
        product_ids = [f'P{100 + i}' for i in range(n_products)]
        
        # Generate transaction data
        transactions = []
        for cust_id in customer_ids:
            # Each customer has between 5 to max_transactions transactions
            n_transactions = random.randint(5, max_transactions)
            
            # Generate transaction dates (last 6 months)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=180)
            
            for _ in range(n_transactions):
                # Random date within the last 6 months
                days_ago = random.randint(0, 180)
                transaction_date = end_date - timedelta(days=days_ago)
                
                # Random number of products in this transaction (1-5)
                n_items = random.randint(1, 5)
                for _ in range(n_items):
                    product = random.choice(product_ids)
                    quantity = random.randint(1, 3)
                    price = round(random.uniform(10, 200), 2)
                    amount = round(price * quantity, 2)
                    
                    transactions.append({
                        'customer_id': cust_id,
                        'transaction_date': transaction_date.strftime('%Y-%m-%d'),
                        'product_id': product,
                        'quantity': quantity,
                        'unit_price': price,
                        'total_amount': amount
                    })
        
        return pd.DataFrame(transactions)
    
    def prepare_features(self, df):
        """Prepare features from transaction data for clustering."""
        # Convert to datetime if not already
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        # Calculate recency (days since last purchase)
        max_date = df['transaction_date'].max()
        recency = df.groupby('customer_id')['transaction_date'].max().apply(
            lambda x: (max_date - x).days
        )
        
        # Calculate frequency (number of transactions)
        frequency = df.groupby('customer_id').size()
        
        # Calculate monetary value (total amount spent)
        monetary = df.groupby('customer_id')['total_amount'].sum()
        
        # Calculate average order value
        avg_order_value = df.groupby('customer_id')['total_amount'].mean()
        
        # Calculate days as customer (days since first purchase)
        days_as_customer = df.groupby('customer_id')['transaction_date'].apply(
            lambda x: (max_date - x.min()).days
        )
        
        # Create features dataframe
        features = pd.DataFrame({
            'recency': recency,
            'frequency': frequency,
            'monetary': monetary,
            'avg_order_value': avg_order_value,
            'days_as_customer': days_as_customer
        })
        
        # Calculate additional metrics
        features['purchase_frequency'] = features['frequency'] / (features['days_as_customer'] / 30)  # purchases per month
        features['avg_days_between_purchases'] = features['days_as_customer'] / features['frequency']
        
        return features
    
    def perform_rfm_analysis(self, df):
        """Perform RFM (Recency, Frequency, Monetary) analysis."""
        # Calculate RFM metrics
        features = self.prepare_features(df)
        
        # Scale the features
        scaled_features = self.scaler.fit_transform(features)
        
        # Apply K-means clustering
        features['cluster'] = self.kmeans.fit_predict(scaled_features)
        
        return features
    
    def analyze_clusters(self, features):
        """Analyze and visualize the clusters."""
        # Calculate cluster statistics
        cluster_stats = features.groupby('cluster').agg({
            'recency': ['mean', 'min', 'max'],
            'frequency': ['mean', 'min', 'max'],
            'monetary': ['mean', 'min', 'max'],
            'purchase_frequency': 'mean',
            'avg_order_value': 'mean'
        }).round(2)
        
        print("\nCluster Statistics:")
        print("-" * 60)
        print(cluster_stats)
        
        # Visualize clusters
        self._plot_clusters(features)
        
        return cluster_stats
    
    def _plot_clusters(self, features):
        """Create visualizations for the clusters."""
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Recency vs Frequency
        plt.subplot(1, 3, 1)
        sns.scatterplot(data=features, x='recency', y='frequency', 
                       hue='cluster', palette='viridis', alpha=0.7, s=80)
        plt.title('Recency vs Frequency')
        plt.xlabel('Recency (days since last purchase)')
        plt.ylabel('Purchase Frequency')
        
        # Plot 2: Frequency vs Monetary
        plt.subplot(1, 3, 2)
        sns.scatterplot(data=features, x='frequency', y='monetary', 
                       hue='cluster', palette='viridis', alpha=0.7, s=80)
        plt.title('Frequency vs Monetary Value')
        plt.xlabel('Purchase Frequency')
        plt.ylabel('Total Amount Spent ($)')
        
        # Plot 3: Recency vs Monetary
        plt.subplot(1, 3, 3)
        sns.scatterplot(data=features, x='recency', y='monetary', 
                       hue='cluster', palette='viridis', alpha=0.7, s=80)
        plt.title('Recency vs Monetary Value')
        plt.xlabel('Recency (days since last purchase)')
        plt.ylabel('Total Amount Spent ($)')
        
        plt.tight_layout()
        plt.show()
        
        # 3D plot of RFM
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            features['recency'],
            features['frequency'],
            features['monetary'],
            c=features['cluster'],
            cmap='viridis',
            s=60,
            alpha=0.8,
            edgecolor='k',
            linewidth=0.5
        )
        
        ax.set_xlabel('Recency (days)')
        ax.set_ylabel('Frequency')
        ax.set_zlabel('Monetary Value ($)')
        ax.set_title('3D RFM Clustering')
        
        plt.colorbar(scatter, ax=ax, pad=0.1)
        plt.tight_layout()
        plt.show()

def load_mall_customers(filepath):
    """Load and preprocess the Mall Customers dataset."""
    try:
        # Try to load the file
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            return None
            
        # Load the data
        df = pd.read_csv(filepath)
        print(f"Successfully loaded {len(df)} customer records from {filepath}")
        
        # Check if required columns exist
        required_columns = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Error: Missing required columns: {', '.join(missing_columns)}")
            print(f"Available columns: {', '.join(df.columns)}")
            return None
        
        # Convert gender to numerical (0 for Female, 1 for Male)
        df['Gender_encoded'] = df['Gender'].map({'Female': 0, 'Male': 1})
        
        return df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        return None

def main():
    # Initialize the segmentation with 5 clusters
    segmentation = RetailCustomerSegmentation(n_clusters=5)
    
    # Use the exact path to the file
    data_file = r"C:\Users\Pradeep M\Downloads\Mall_Customers.csv"
    
    print(f"Loading customer data from {data_file}...")
    try:
        # Read the file directly
        df = pd.read_csv(data_file)
        print(f"Successfully loaded {len(df)} customer records")
        
        # Display first few rows to verify data
        print("\nFirst few rows of the dataset:")
        print(df.head())
        
        # Check required columns
        required_columns = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"\nError: Missing required columns: {', '.join(missing_columns)}")
            print(f"Available columns: {', '.join(df.columns)}")
            return
            
        # Convert gender to numerical
        df['Gender_encoded'] = df['Gender'].map({'Female': 0, 'Male': 1})
        print("\nData loaded and preprocessed successfully!")
        
    except Exception as e:
        print(f"\nError loading data: {str(e)}")
        print("Please check if the file exists and is accessible.")
        return
    
    # Prepare features for clustering
    print("\nPreparing features for clustering...")
    X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-means clustering
    print("Performing K-means clustering...")
    df['Cluster'] = segmentation.kmeans.fit_predict(X_scaled)
    
    # Save the results
    output_file = 'mall_customer_segments.csv'
    df.to_csv(output_file, index=False)
    print(f"\nSegmentation results saved to {output_file}")
    
    # Analyze and visualize the clusters
    print("\nAnalyzing customer segments...")
    
    # Visualize the clusters
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Annual Income vs Spending Score
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', 
                   hue='Cluster', palette='viridis', alpha=0.7, s=80)
    plt.title('Annual Income vs Spending Score')
    
    # Plot 2: Age vs Spending Score
    plt.subplot(1, 2, 2)
    sns.scatterplot(data=df, x='Age', y='Spending Score (1-100)', 
                   hue='Cluster', palette='viridis', alpha=0.7, s=80)
    plt.title('Age vs Spending Score')
    
    plt.tight_layout()
    plt.show()
    
    # 3D Visualization
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        df['Age'],
        df['Annual Income (k$)'],
        df['Spending Score (1-100)'],
        c=df['Cluster'],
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
    
    plt.colorbar(scatter, ax=ax, pad=0.1)
    plt.tight_layout()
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
    
    # Print segment descriptions
    print("\nSegment Descriptions:")
    print("-" * 60)
    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster]
        size = len(cluster_data)
        
        # Calculate metrics
        avg_age = cluster_data['Age'].mean()
        avg_income = cluster_data['Annual Income (k$)'].mean()
        avg_spending = cluster_data['Spending Score (1-100)'].mean()
        
        # Determine segment type based on metrics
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
        
        print(f"\nSegment {cluster} - {segment_type} ({size} customers, {size/len(df)*100:.1f}%)")
        print(f"- Average Age: {avg_age:.1f} years")
        print(f"- Average Annual Income: ${avg_income:,.0f}k")
        print(f"- Average Spending Score: {avg_spending:.1f}/100")

if __name__ == "__main__":
    main()
