import pickle
import glob
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr


def load_blimp_results(filepath):
    """
    Load BLiMP results from pickle file and extract representations and margins.
    
    Returns:
        X: numpy array of stacked representations
        y: numpy array of margins
        model: model name
        checkpoint: checkpoint name
    """
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    
    model = data.get("model", "unknown")
    checkpoint = data.get("checkpoint", "unknown")
    results = data.get("results", [])
    
    representations = []
    margins = []
    
    for result in results:
        # Extract representation
        rep = result.get("representation")
        if rep is None:
            continue
        
        # Convert tensor to numpy if needed
        if hasattr(rep, 'numpy'):
            rep = rep.numpy()
        elif hasattr(rep, 'cpu'):
            rep = rep.cpu().numpy()
        elif not isinstance(rep, np.ndarray):
            continue
        
        # Ensure it's 1D
        if rep.ndim > 1:
            rep = rep.flatten()
        
        # Extract margin
        margin = result.get("margin")
        if margin is None:
            continue
        
        representations.append(rep)
        margins.append(float(margin))
    
    if len(representations) == 0:
        return None, None, model, checkpoint
    
    # Stack representations and check dimensions
    X = np.stack(representations)
    y = np.array(margins)
    
    # Ensure all representations have the same dimension
    if X.shape[0] == 0:
        return None, None, model, checkpoint
    
    return X, y, model, checkpoint


def train_and_evaluate(X, y):
    """
    Train Ridge regression probe and evaluate on test set.
    
    Returns:
        r2: R² score
        pearson_r: Pearson correlation coefficient
        mse: Mean Squared Error
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train probe
    probe = Ridge(alpha=1.0)
    probe.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = probe.predict(X_test)
    
    # Compute metrics
    r2 = r2_score(y_test, y_pred)
    pearson_r, _ = pearsonr(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    return r2, pearson_r, mse


def main():
    # Find all BLiMP result files
    result_files = sorted(glob.glob("blimp_results_*.pkl"))
    
    if len(result_files) == 0:
        print("No BLiMP result files found!")
        return
    
    print(f"Found {len(result_files)} result files to process.\n")
    
    # Store results for summary table
    summary_results = []
    
    # Process each file
    for filepath in result_files:
        filename = os.path.basename(filepath)
        print(f"Processing: {filename}")
        
        # Load data
        X, y, model, checkpoint = load_blimp_results(filepath)
        
        if X is None or y is None:
            print(f"  Warning: Could not load valid data from {filename}\n")
            continue
        
        if len(X) == 0:
            print(f"  Warning: No valid examples in {filename}\n")
            continue
        
        print(f"  Loaded {len(X)} examples with representation dimension {X.shape[1]}")
        
        # Train and evaluate
        r2, pearson_r, mse = train_and_evaluate(X, y)
        
        # Print results
        print("=" * 40)
        print(f"Model: {model}")
        print(f"Checkpoint: {checkpoint}")
        print(f"R²: {r2:.4f}")
        print(f"Pearson r: {pearson_r:.4f}")
        print(f"MSE: {mse:.4f}")
        print("=" * 40)
        print()
        
        # Store for summary
        summary_results.append({
            "model": model,
            "checkpoint": checkpoint,
            "r2": r2,
            "pearson_r": pearson_r,
            "mse": mse
        })
    
    # Create and display summary table
    if summary_results:
        df_summary = pd.DataFrame(summary_results)
        print("\n" + "=" * 80)
        print("Summary Table")
        print("=" * 80)
        print(df_summary.to_string(index=False))
        print("=" * 80)
        
        # Save summary to CSV
        df_summary.to_csv("probe_results_summary.csv", index=False)
        print("\nSummary saved to probe_results_summary.csv")


if __name__ == "__main__":
    main()
