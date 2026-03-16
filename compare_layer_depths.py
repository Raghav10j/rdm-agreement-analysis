import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Constants
RANDOM_SEED = 42
RIDGE_ALPHA = 10.0

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def load_dataset(filename):
    """Load RDM dataset from pickle file."""
    with open(filename, "rb") as f:
        data = pickle.load(f)
    
    X = data["features"]
    y = data["accuracy"]
    
    return X, y


def train_ridge_and_evaluate(X, y, layer_name):
    """Train Ridge(alpha=10.0) and evaluate on test set."""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )
    
    # Train Ridge regression
    ridge = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_SEED)
    ridge.fit(X_train, y_train)
    
    # Predict
    y_pred_test = ridge.predict(X_test)
    
    # Evaluate
    r2 = r2_score(y_test, y_pred_test)
    spearman_r, _ = spearmanr(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    
    return {
        "layer_depth": layer_name,
        "r2": r2,
        "spearman_r": spearman_r,
        "mse": mse,
        "mae": mae,
        "y_test": y_test,
        "y_pred": y_pred_test
    }


def plot_predicted_vs_true_comparison(results_dict):
    """Create 2x2 subplot grid showing predicted vs true for each layer depth."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    layer_order = ["25%", "50%", "75%", "Full"]
    
    for idx, layer_name in enumerate(layer_order):
        if layer_name not in results_dict:
            axes[idx].axis('off')
            continue
        
        result = results_dict[layer_name]
        y_test = result["y_test"]
        y_pred = result["y_pred"]
        r2 = result["r2"]
        spearman_r = result["spearman_r"]
        
        axes[idx].scatter(y_test, y_pred, alpha=0.6, s=50)
        
        # Add diagonal line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[idx].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
        
        axes[idx].set_xlabel('True Accuracy', fontsize=11)
        axes[idx].set_ylabel('Predicted Accuracy', fontsize=11)
        axes[idx].set_title(f'{layer_name} Layer Depth\nR² = {r2:.4f}, Spearman r = {spearman_r:.4f}', fontsize=12)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle(f'RDM-Based Accuracy Prediction Comparison\nRidge Regression (alpha={RIDGE_ALPHA})', fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig("layer_depth_comparison_predictions.png", dpi=300, bbox_inches='tight')
    print("Saved layer_depth_comparison_predictions.png")
    plt.close()


def plot_metrics_comparison(results_dict):
    """Create bar charts comparing performance metrics across layer depths."""
    layer_order = ["25%", "50%", "75%", "Full"]
    
    # Extract metrics
    r2_scores = [results_dict[layer]["r2"] for layer in layer_order if layer in results_dict]
    spearman_scores = [results_dict[layer]["spearman_r"] for layer in layer_order if layer in results_dict]
    mse_scores = [results_dict[layer]["mse"] for layer in layer_order if layer in results_dict]
    mae_scores = [results_dict[layer]["mae"] for layer in layer_order if layer in results_dict]
    layers = [layer for layer in layer_order if layer in results_dict]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    colors = ['steelblue', 'mediumseagreen', 'coral', 'plum']
    
    # R² comparison
    axes[0, 0].bar(layers, r2_scores, color=colors[:len(layers)])
    axes[0, 0].set_ylabel('R² Score', fontsize=11)
    axes[0, 0].set_title('R² Score Comparison', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    axes[0, 0].set_ylim([0, max(r2_scores) * 1.1])
    
    # Spearman correlation
    axes[0, 1].bar(layers, spearman_scores, color=colors[:len(layers)])
    axes[0, 1].set_ylabel('Spearman Correlation', fontsize=11)
    axes[0, 1].set_title('Spearman Correlation Comparison', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    axes[0, 1].set_ylim([0, max(spearman_scores) * 1.1])
    
    # MSE comparison
    axes[1, 0].bar(layers, mse_scores, color=colors[:len(layers)])
    axes[1, 0].set_ylabel('Mean Squared Error', fontsize=11)
    axes[1, 0].set_title('MSE Comparison', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # MAE comparison
    axes[1, 1].bar(layers, mae_scores, color=colors[:len(layers)])
    axes[1, 1].set_ylabel('Mean Absolute Error', fontsize=11)
    axes[1, 1].set_title('MAE Comparison', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Performance Metrics Comparison Across Layer Depths\nRidge Regression (alpha={RIDGE_ALPHA})', fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig("layer_depth_comparison_metrics.png", dpi=300, bbox_inches='tight')
    print("Saved layer_depth_comparison_metrics.png")
    plt.close()


def plot_overlay_comparison(results_dict):
    """Create overlay scatter plot with all layer depths."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = {'25%': 'steelblue', '50%': 'mediumseagreen', '75%': 'coral', 'Full': 'plum'}
    markers = {'25%': 'o', '50%': 's', '75%': '^', 'Full': 'D'}
    
    for layer_name in ["25%", "50%", "75%", "Full"]:
        if layer_name not in results_dict:
            continue
        
        result = results_dict[layer_name]
        y_test = result["y_test"]
        y_pred = result["y_pred"]
        
        ax.scatter(y_test, y_pred, alpha=0.5, s=50, 
                  color=colors[layer_name], marker=markers[layer_name], 
                  label=f'{layer_name} Layer')
    
    # Add diagonal line
    all_y_test = np.concatenate([results_dict[layer]["y_test"] for layer in results_dict.keys()])
    all_y_pred = np.concatenate([results_dict[layer]["y_pred"] for layer in results_dict.keys()])
    min_val = min(all_y_test.min(), all_y_pred.min())
    max_val = max(all_y_test.max(), all_y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Perfect prediction')
    
    ax.set_xlabel('True Accuracy', fontsize=12)
    ax.set_ylabel('Predicted Accuracy', fontsize=12)
    ax.set_title(f'RDM-Based Accuracy Prediction: All Layer Depths\nRidge Regression (alpha={RIDGE_ALPHA})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("layer_depth_comparison_overlay.png", dpi=300, bbox_inches='tight')
    print("Saved layer_depth_comparison_overlay.png")
    plt.close()


def main():
    print("="*60)
    print("Layer Depth Comparison Analysis")
    print(f"Using Ridge Regression (alpha={RIDGE_ALPHA})")
    print("="*60)
    
    # Define datasets
    datasets = {
        "25%": "rdm_dataset_25pct_layer.pkl",
        "50%": "rdm_dataset_middle_layer.pkl",
        "75%": "rdm_dataset_75pct_layer.pkl",
        "Full": "rdm_dataset.pkl"
    }
    
    results_dict = {}
    
    # Load and evaluate each dataset
    for layer_name, filename in datasets.items():
        print(f"\n{'='*60}")
        print(f"Processing {layer_name} Layer Depth")
        print(f"{'='*60}")
        
        try:
            X, y = load_dataset(filename)
            print(f"Loaded: {X.shape[0]} samples, {X.shape[1]} features")
            
            result = train_ridge_and_evaluate(X, y, layer_name)
            results_dict[layer_name] = result
            
            print(f"Test Results:")
            print(f"  R²: {result['r2']:.4f}")
            print(f"  Spearman r: {result['spearman_r']:.4f}")
            print(f"  MSE: {result['mse']:.4f}")
            print(f"  MAE: {result['mae']:.4f}")
            
        except FileNotFoundError:
            print(f"Warning: {filename} not found. Skipping {layer_name} layer depth.")
        except Exception as e:
            print(f"Error processing {layer_name} layer depth: {e}")
    
    if len(results_dict) == 0:
        print("\nError: No datasets were successfully loaded.")
        return
    
    # Create comparison DataFrame
    comparison_data = []
    for layer_name in ["25%", "50%", "75%", "Full"]:
        if layer_name in results_dict:
            result = results_dict[layer_name]
            comparison_data.append({
                "layer_depth": result["layer_depth"],
                "r2": result["r2"],
                "spearman_r": result["spearman_r"],
                "mse": result["mse"],
                "mae": result["mae"]
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Comparison Summary")
    print(f"{'='*60}")
    print(comparison_df.to_string(index=False))
    
    # Save results
    comparison_df.to_csv("layer_depth_comparison_results.csv", index=False)
    print(f"\nSaved layer_depth_comparison_results.csv")
    
    # Create visualizations
    print(f"\n{'='*60}")
    print("Creating visualizations...")
    print(f"{'='*60}")
    
    plot_predicted_vs_true_comparison(results_dict)
    plot_metrics_comparison(results_dict)
    plot_overlay_comparison(results_dict)
    
    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
