"""
Visualization Utility for Accuracy Metrics Results

This script loads accuracy metrics from CSV files and generates visualization plots.
It helps analyze model performance across batches or time periods.

Usage:
    python src/utils/plot_results.py

Prerequisites:
    - Results CSV file at: tests/data/measures/accuracy.csv
    - matplotlib and pandas installed
"""

import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_accuracy_results(results_file: str = "tests/data/measures/accuracy.csv") -> None:
    """
    Load accuracy metrics and generate visualization plot.
    
    Args:
        results_file: Path to the CSV file containing accuracy metrics
                     Expected columns: score (accuracy per batch)
    """
    # Check if the file exists before trying to read it
    if not os.path.exists(results_file):
        print(f"Error: Results file not found at '{results_file}'")
        print("Please make sure you have successfully run the test suite first.")
        print("Expected location: tests/data/measures/accuracy.csv")
        return

    # Load the results
    df = pd.read_csv(results_file)

    # Create the plot
    plt.figure(figsize=(12, 7))
    plt.plot(
        df.index,
        df['score'],
        marker='o',
        linestyle='--',
        color='blue',
        label='Accuracy per Batch'
    )
    
    plt.title('Model Accuracy per Batch (Batch Size: 10,000)', fontsize=14, fontweight='bold')
    plt.xlabel('Batch Number', fontsize=12)
    plt.ylabel('Accuracy Score', fontsize=12)
    plt.xticks(df.index)  # Ensure x-axis ticks are integers for each batch
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.ylim(0, 1.05)  # Set y-axis limits for accuracy (0 to 1)
    plt.legend(fontsize=11)

    # Save the plot to a file and show it
    plt.savefig("accuracy_batch_results.png", dpi=300, bbox_inches='tight')
    print("✓ Plot saved to accuracy_batch_results.png")
    plt.show()


if __name__ == "__main__":
    plot_accuracy_results()
