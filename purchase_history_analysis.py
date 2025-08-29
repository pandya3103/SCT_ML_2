import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import random
from collections import defaultdict

class PurchaseHistoryAnalyzer:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.product_categories = [
            'Electronics', 'Clothing', 'Groceries', 'Home', 'Beauty',
            'Sports', 'Books', 'Toys', 'Health', 'Automotive'
        ]
    
    def generate_sample_data(self, n_customers=200, max_transactions=50):
        """Generate sample purchase history data"""
        np.random.seed(42)
        
        # Generate customer data
        customers = []
        for i in range(1, n_customers + 1):
            customers.append({
                'customer_id': f'C{1000 + i}',
                'join_date': datetime.now() - timedelta(days=random.randint(30, 365)),
                'location': random.choice(['Urban', 'Suburban', 'Rural']),
                'age_group': random.choice(['18-24', '25-34', '35-44', '45-54', '55+'])
            })
        
        # Generate transaction data
        transactions = []
        for customer in customers:
            # Each customer has between 5 to max_transactions transactions
            n_transactions = random.randint(5, max_transactions)
            
            # Generate transaction dates (from join date to now)
            join_date = customer['join_date']
            days_since_join = (datetime.now() - join_date).days
            
            for _ in range(n_transactions):
                # Random date within customer's lifetime
                days_ago = random.randint(0, days_since_join)
                transaction_date = datetime.now() - timedelta(days=days_ago)
                
                # Generate 1-5 items per transaction
                n_items = random.randint(1, 5)
                for _ in range(n_items):
                    category = random.choice(self.product_categories)
                    price = round(random.uniform(5, 200), 2)
                    quantity = random.randint(1, 3)
                    
                    transactions.append({
                        'transaction_id': f'T{len(transactions) + 1}',
                        'customer_id': customer['customer_id'],
                        'transaction_date': transaction_date,
                        'product_category': category,
                        'quantity': quantity,
                        'unit_price': price,
                        'total_amount': round(price * quantity, 2)
                    })
        
        return pd.DataFrame(customers), pd.DataFrame(transactions)
    
    def calculate_purchase_metrics(self, customers_df, transactions_df):
        """Calculate purchase behavior metrics for each customer"""
        # Basic transaction metrics
        metrics = transactions_df.groupby('customer_id').agg({
            'transaction_date': ['count', 'max'],
            'total_amount': ['sum', 'mean'],
            'quantity': 'sum'
        })
        
        # Flatten column names
        metrics.columns = ['_'.join(col).strip() for col in metrics.columns.values]
        metrics = metrics.rename(columns={
            'transaction_date_count': 'purchase_frequency',
            'transaction_date_max': 'last_purchase_date',
            'total_amount_sum': 'total_spent',
            'total_amount_mean': 'avg_transaction_value',
            'quantity_sum': 'total_items_purchased'
        })
        
        # Calculate recency (days since last purchase)
        metrics['days_since_last_purchase'] = (datetime.now() - metrics['last_purchase_date']).dt.days
        
        # Calculate customer lifetime (days since first purchase)
        first_purchase = transactions_df.groupby('customer_id')['transaction_date'].min()
        metrics['customer_lifetime_days'] = (datetime.now() - first_purchase).dt.days
        
        # Calculate purchase frequency (purchases per month)
        metrics['purchases_per_month'] = metrics['purchase_frequency'] / (metrics['customer_lifetime_days'] / 30)
        
        # Calculate average days between purchases
        metrics['avg_days_between_purchases'] = metrics['customer_lifetime_days'] / metrics['purchase_frequency']
        
        # Add category preferences
        category_pivot = pd.pivot_table(
            transactions_df,
            index='customer_id',
            columns='product_category',
            values='total_amount',
            aggfunc='sum',
            fill_value=0
        )
        
        # Calculate category share of wallet
        category_share = category_pivot.div(category_pivot.sum(axis=1), axis=0)
        category_share = category_share.add_prefix('cat_share_')
        
        # Merge all features
        features = customers_df.set_index('customer_id')\
            .join(metrics, how='right')\
            .join(category_share, how='left')
        
        # Fill any NA values
        features = features.fillna(0)
        
        return features
    
    def analyze_purchase_patterns(self, features):
        """Perform clustering on purchase behavior"""
        # Select numerical features for clustering
        numerical_cols = [
            'purchase_frequency', 'total_spent', 'avg_transaction_value',
            'days_since_last_purchase', 'purchases_per_month',
            'avg_days_between_purchases'
        ]
        
        # Add category share features
        numerical_cols += [f'cat_share_{cat}' for cat in self.product_categories]
        
        # Scale the features
        X = features[numerical_cols]
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform clustering
        features['cluster'] = self.kmeans.fit_predict(X_scaled)
        
        return features
    
    def plot_cluster_analysis(self, features):
        """Create visualizations of customer segments"""
        # Set style
        sns.set(style="whitegrid")
        
        # 1. Spending Patterns
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        sns.boxplot(data=features, x='cluster', y='total_spent', showfliers=False)
        plt.title('Total Spending by Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Total Amount Spent ($)')
        
        plt.subplot(1, 2, 2)
        sns.boxplot(data=features, x='cluster', y='avg_transaction_value', showfliers=False)
        plt.title('Average Transaction Value by Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Average Transaction Value ($)')
        
        plt.tight_layout()
        plt.show()
        
        # 2. Purchase Frequency and Recency
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        sns.boxplot(data=features, x='cluster', y='purchases_per_month', showfliers=False)
        plt.title('Monthly Purchase Frequency by Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Purchases per Month')
        
        plt.subplot(1, 2, 2)
        sns.boxplot(data=features, x='cluster', y='days_since_last_purchase', showfliers=False)
        plt.title('Days Since Last Purchase by Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Days Since Last Purchase')
        
        plt.tight_layout()
        plt.show()
        
        # 3. Category Preferences Heatmap
        plt.figure(figsize=(12, 8))
        
        # Calculate average category shares by cluster
        category_cols = [f'cat_share_{cat}' for cat in self.product_categories]
        category_means = features.groupby('cluster')[category_cols].mean()
        
        # Rename columns for display
        display_cols = [col.replace('cat_share_', '') for col in category_cols]
        category_means.columns = display_cols
        
        # Create heatmap
        sns.heatmap(
            category_means.T,
            cmap='YlGnBu',
            annot=True,
            fmt='.2f',
            linewidths=0.5
        )
        
        plt.title('Average Category Share by Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Product Category')
        plt.tight_layout()
        plt.show()
        
        # 4. 3D Visualization
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            features['total_spent'],
            features['purchases_per_month'],
            features['days_since_last_purchase'],
            c=features['cluster'],
            cmap='viridis',
            s=50,
            alpha=0.7
        )
        
        ax.set_xlabel('Total Spent ($)')
        ax.set_ylabel('Purchases/Month')
        ax.set_zlabel('Days Since Last Purchase')
        ax.set_title('3D Customer Segmentation')
        
        plt.colorbar(scatter, ax=ax, pad=0.1)
        plt.tight_layout()
        plt.show()

def main():
    print("Customer Purchase History Analysis")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = PurchaseHistoryAnalyzer(n_clusters=5)
    
    # Generate sample data
    print("\nGenerating sample purchase history data...")
    customers_df, transactions_df = analyzer.generate_sample_data(n_customers=200)
    
    print(f"Generated data for {len(customers_df)} customers with {len(transactions_df)} transactions")
    
    # Calculate purchase metrics
    print("\nCalculating purchase behavior metrics...")
    features = analyzer.calculate_purchase_metrics(customers_df, transactions_df)
    
    # Perform clustering
    print("Performing customer segmentation...")
    features = analyzer.analyze_purchase_patterns(features)
    
    # Save results
    output_file = 'customer_purchase_segments.csv'
    features.to_csv(output_file)
    print(f"\nSegmentation results saved to {output_file}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    analyzer.plot_cluster_analysis(features)
    
    # Print segment analysis
    print("\nSegment Analysis:")
    print("-" * 60)
    
    for cluster in sorted(features['cluster'].unique()):
        cluster_data = features[features['cluster'] == cluster]
        size = len(cluster_data)
        
        # Calculate key metrics
        metrics = {
            'size': size,
            'pct_total': (size / len(features)) * 100,
            'avg_spend': cluster_data['total_spent'].mean(),
            'avg_freq': cluster_data['purchases_per_month'].mean(),
            'recency': cluster_data['days_since_last_purchase'].mean(),
            'top_category': cluster_data[[f'cat_share_{cat}' for cat in analyzer.product_categories]]
                          .mean().idxmax().replace('cat_share_', '')
        }
        
        # Determine segment type
        if metrics['avg_spend'] > features['total_spent'].quantile(0.75) and \
           metrics['recency'] < features['days_since_last_purchase'].quantile(0.25):
            segment_type = "High-Value Loyal Customers"
        elif metrics['avg_freq'] > features['purchases_per_month'].quantile(0.75):
            segment_type = "Frequent Shoppers"
        elif metrics['recency'] > features['days_since_last_purchase'].quantile(0.75):
            segment_type = "At-Risk Customers"
        elif metrics['avg_spend'] < features['total_spent'].quantile(0.25):
            segment_type = "Budget Shoppers"
        else:
            segment_type = "Average Customers"
        
        print(f"\nSegment {cluster} - {segment_type} ({metrics['size']} customers, {metrics['pct_total']:.1f}%)")
        print(f"- Average Total Spent: ${metrics['avg_spend']:,.2f}")
        print(f"- Average Purchases/Month: {metrics['avg_freq']:.1f}")
        print(f"- Days Since Last Purchase: {metrics['recency']:.1f}")
        print(f"- Top Category: {metrics['top_category']}")

if __name__ == "__main__":
    main()
