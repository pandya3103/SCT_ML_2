import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class RetailCustomerSegmentation:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    
    def create_sample_data(self):
        """Create a sample dataset similar to Mall_Customers.csv"""
        np.random.seed(42)
        n_samples = 200
        
        # Generate sample data
        data = {
            'CustomerID': range(1, n_samples + 1),
            'Gender': np.random.choice(['Male', 'Female'], size=n_samples, p=[0.45, 0.55]),
            'Age': np.random.normal(35, 12, n_samples).clip(18, 70).astype(int),
            'Annual Income (k$)': np.random.normal(60, 20, n_samples).clip(15, 140).astype(int),
            'Spending Score (1-100)': np.random.normal(50, 25, n_samples).clip(1, 100).astype(int)
        }
        
        # Create some clusters in the data
        data['Annual Income (k$)'] = np.where(
            data['Age'] < 30, 
            np.random.normal(40, 10, n_samples).clip(15, 70).astype(int),
            data['Annual Income (k$)']
        )
        
        data['Spending Score (1-100)'] = np.where(
            (data['Age'] < 35) & (data['Annual Income (k$)'] > 50),
            np.random.normal(70, 10, n_samples).clip(60, 100).astype(int),
            data['Spending Score (1-100)']
        )
        
        return pd.DataFrame(data)
    
    def analyze_customers(self, df):
        """Perform customer segmentation analysis"""
        # Prepare features
        X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform clustering
        df['Cluster'] = self.kmeans.fit_predict(X_scaled)
        
        return df
    
    def plot_clusters(self, df):
        """Create visualizations of the clusters"""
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
        
        return fig

def main():
    print("Retail Customer Segmentation Demo")
    print("=" * 50)
    
    # Initialize the segmentation
    segmentation = RetailCustomerSegmentation(n_clusters=5)
    
    # Create sample data
    print("\nGenerating sample customer data...")
    df = segmentation.create_sample_data()
    
    # Display sample data
    print("\nSample data (first 5 rows):")
    print(df.head())
    
    # Perform segmentation
    print("\nPerforming customer segmentation...")
    df = segmentation.analyze_customers(df)
    
    # Show cluster distribution
    print("\nCluster distribution:")
    print(df['Cluster'].value_counts().sort_index())
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    segmentation.plot_clusters(df)
    
    # Save results
    output_file = 'customer_segments_demo.csv'
    df.to_csv(output_file, index=False)
    print(f"\nSegmentation results saved to {output_file}")
    
    # Print segment descriptions
    print("\nSegment Descriptions:")
    print("-" * 60)
    
    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster]
        size = len(cluster_data)
        
        avg_age = cluster_data['Age'].mean()
        avg_income = cluster_data['Annual Income (k$)'].mean()
        avg_spending = cluster_data['Spending Score (1-100)'].mean()
        
        # Determine segment type
        if avg_income > 70 and avg_spending > 60:
            segment_type = "High-Value Big Spenders"
        elif avg_income > 70 and avg_spending < 40:
            segment_type = "High-Income Conservative Spenders"
        elif avg_age < 30 and avg_spending > 60:
            segment_type = "Young Big Spenders"
        elif avg_age > 50 and avg_income < 50:
            segment_type = "Seniors with Limited Budget"
        else:
            segment_type = "Average Customers"
        
        print(f"\nSegment {cluster} - {segment_type} ({size} customers, {size/len(df)*100:.1f}%)")
        print(f"- Average Age: {avg_age:.1f} years")
        print(f"- Average Annual Income: ${avg_income:,.0f}k")
        print(f"- Average Spending Score: {avg_spending:.1f}/100")

if __name__ == "__main__":
    main()
