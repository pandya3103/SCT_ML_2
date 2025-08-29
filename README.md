# Retail Customer Segmentation using K-means Clustering

This project implements customer segmentation using K-means clustering to group retail store customers based on their purchase history. The analysis focuses on understanding customer behavior patterns through their spending habits and purchase frequency.

## Features

- Data preprocessing and feature engineering for purchase history data
- K-means clustering implementation for customer segmentation
- Visualization of customer segments in 2D and 3D
- Detailed analysis of purchase patterns within each segment
- Export functionality for segmented customer data

## Requirements

- Python 3.6+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/customer-segmentation.git
   cd customer-segmentation
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place your `Mall_Customers.csv` file in the project directory
2. Run the script:
   ```bash
   python working_segmentation.py
   ```

## Output

- Visualizations of customer segments
- `customer_segments.csv` with cluster assignments
- Console output with cluster statistics

## Project Structure

- `working_segmentation.py` - Main script for customer segmentation
- `customer_segmentation.py` - Alternative implementation with more features
- `requirements.txt` - Python dependencies
- `.gitignore` - Specifies intentionally untracked files

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
