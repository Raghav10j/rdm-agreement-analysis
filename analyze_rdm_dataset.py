import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    median_absolute_error
)
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Constants
RANDOM_SEED = 42

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def load_dataset(filename="rdm_dataset_75pct_layer.pkl"):
    """Load RDM dataset from pickle file."""
    with open(filename, "rb") as f:
        data = pickle.load(f)
    
    X = data["features"]
    y = data["accuracy"]
    models = data["model"]
    checkpoints = data["checkpoint"]
    
    print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Display layer information if available
    if "layer_type" in data:
        print(f"Layer type: {data['layer_type']}")
    if "layer_index" in data and data["layer_index"] is not None:
        layer_indices = data["layer_index"]
        if isinstance(layer_indices, np.ndarray):
            unique_layers = np.unique(layer_indices)
            print(f"75% layer indices used: {unique_layers}")
    
    return X, y, models, checkpoints


def compute_metrics(y_true, y_pred, model_name, split="test"):
    """Compute comprehensive metrics for a model."""
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    median_ae = median_absolute_error(y_true, y_pred)
    pearson_r, _ = pearsonr(y_true, y_pred)
    spearman_r, _ = spearmanr(y_true, y_pred)
    
    return {
        "model": model_name,
        "split": split,
        "r2": r2,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "median_ae": median_ae,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r
    }


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple regression models and evaluate them."""
    models = {}
    results = []
    
    # 1. Ridge Regression (multiple alpha values)
    print("\nTraining Ridge Regression...")
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        model_name = f"Ridge (alpha={alpha})"
        models[model_name] = model
        
        results.append(compute_metrics(y_train, y_pred_train, model_name, "train"))
        results.append(compute_metrics(y_test, y_pred_test, model_name, "test"))
    
    # 2. Lasso Regression
    print("Training Lasso Regression...")
    for alpha in [0.1, 1.0, 10.0]:
        model = Lasso(alpha=alpha, random_state=RANDOM_SEED, max_iter=5000)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        model_name = f"Lasso (alpha={alpha})"
        models[model_name] = model
        
        results.append(compute_metrics(y_train, y_pred_train, model_name, "train"))
        results.append(compute_metrics(y_test, y_pred_test, model_name, "test"))
    
    # 3. ElasticNet
    print("Training ElasticNet...")
    for alpha in [0.1, 1.0, 10.0]:
        model = ElasticNet(alpha=alpha, l1_ratio=0.5, random_state=RANDOM_SEED, max_iter=5000)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        model_name = f"ElasticNet (alpha={alpha})"
        models[model_name] = model
        
        results.append(compute_metrics(y_train, y_pred_train, model_name, "train"))
        results.append(compute_metrics(y_test, y_pred_test, model_name, "test"))
    
    # 4. Random Forest
    print("Training Random Forest...")
    for n_estimators in [50, 100, 200]:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=10,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        model_name = f"RandomForest (n_est={n_estimators})"
        models[model_name] = model
        
        results.append(compute_metrics(y_train, y_pred_train, model_name, "train"))
        results.append(compute_metrics(y_test, y_pred_test, model_name, "test"))
    
    return models, results


def plot_predicted_vs_true(models_dict, X_train, X_test, y_train, y_test):
    """Create predicted vs true scatter plots for each model."""
    # Select best model from each type for visualization
    selected_models = {}
    
    # Get best Ridge
    ridge_models = {k: v for k, v in models_dict.items() if "Ridge" in k}
    if ridge_models:
        selected_models["Ridge (best)"] = list(ridge_models.values())[0]
    
    # Get best Lasso
    lasso_models = {k: v for k, v in models_dict.items() if "Lasso" in k}
    if lasso_models:
        selected_models["Lasso (best)"] = list(lasso_models.values())[0]
    
    # Get best ElasticNet
    enet_models = {k: v for k, v in models_dict.items() if "ElasticNet" in k}
    if enet_models:
        selected_models["ElasticNet (best)"] = list(enet_models.values())[0]
    
    # Get best RandomForest
    rf_models = {k: v for k, v in models_dict.items() if "RandomForest" in k}
    if rf_models:
        selected_models["RandomForest (best)"] = list(rf_models.values())[0]
    
    n_models = len(selected_models)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, (model_name, model) in enumerate(selected_models.items()):
        if idx >= 4:
            break
        
        y_pred_test = model.predict(X_test)
        r2 = r2_score(y_test, y_pred_test)
        
        axes[idx].scatter(y_test, y_pred_test, alpha=0.6, s=50)
        
        # Add diagonal line
        min_val = min(y_test.min(), y_pred_test.min())
        max_val = max(y_test.max(), y_pred_test.max())
        axes[idx].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        axes[idx].set_xlabel('True Accuracy', fontsize=11)
        axes[idx].set_ylabel('Predicted Accuracy', fontsize=11)
        axes[idx].set_title(f'{model_name} (75% Layer Depth)\nR² = {r2:.4f}', fontsize=12)
        axes[idx].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_models, 4):
        axes[idx].axis('off')
    
    plt.suptitle('RDM Model Predictions (75% Layer Depth)', fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig("rdm_model_predictions_75pct_layer.png", dpi=300, bbox_inches='tight')
    print("Saved rdm_model_predictions_75pct_layer.png")
    plt.close()


def plot_residuals(models_dict, X_test, y_test):
    """Create residual plots for best models."""
    # Select one best model from each type
    selected_models = {}
    
    ridge_models = {k: v for k, v in models_dict.items() if "Ridge" in k}
    if ridge_models:
        selected_models["Ridge"] = list(ridge_models.values())[0]
    
    rf_models = {k: v for k, v in models_dict.items() if "RandomForest" in k}
    if rf_models:
        selected_models["RandomForest"] = list(rf_models.values())[0]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, (model_name, model) in enumerate(selected_models.items()):
        if idx >= 2:
            break
        
        y_pred = model.predict(X_test)
        residuals = y_test - y_pred
        
        # Residuals vs Predicted
        axes[idx].scatter(y_pred, residuals, alpha=0.6, s=50)
        axes[idx].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[idx].set_xlabel('Predicted Accuracy', fontsize=11)
        axes[idx].set_ylabel('Residuals', fontsize=11)
        axes[idx].set_title(f'{model_name} (75% Layer Depth) - Residuals vs Predicted', fontsize=12)
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("rdm_residual_plots_75pct_layer.png", dpi=300, bbox_inches='tight')
    print("Saved rdm_residual_plots_75pct_layer.png")
    plt.close()
    
    # Residual distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, (model_name, model) in enumerate(selected_models.items()):
        if idx >= 2:
            break
        
        y_pred = model.predict(X_test)
        residuals = y_test - y_pred
        
        axes[idx].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[idx].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[idx].set_xlabel('Residuals', fontsize=11)
        axes[idx].set_ylabel('Frequency', fontsize=11)
        axes[idx].set_title(f'{model_name} (75% Layer Depth) - Residual Distribution', fontsize=12)
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("rdm_residual_distributions_75pct_layer.png", dpi=300, bbox_inches='tight')
    print("Saved rdm_residual_distributions_75pct_layer.png")
    plt.close()


def plot_model_comparison(results_df):
    """Create model comparison bar charts."""
    # Filter test results only
    test_results = results_df[results_df["split"] == "test"].copy()
    
    # Select best model from each type
    best_models = []
    for model_type in ["Ridge", "Lasso", "ElasticNet", "RandomForest"]:
        type_results = test_results[test_results["model"].str.contains(model_type)]
        if len(type_results) > 0:
            best = type_results.loc[type_results["r2"].idxmax()]
            best_models.append(best)
    
    if len(best_models) == 0:
        print("No models to compare")
        return
    
    comparison_df = pd.DataFrame(best_models)
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # R² comparison
    axes[0, 0].barh(comparison_df["model"], comparison_df["r2"], color='steelblue')
    axes[0, 0].set_xlabel('R² Score', fontsize=11)
    axes[0, 0].set_title('Model Comparison: R² Score (75% Layer Depth)', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # MSE comparison
    axes[0, 1].barh(comparison_df["model"], comparison_df["mse"], color='coral')
    axes[0, 1].set_xlabel('Mean Squared Error', fontsize=11)
    axes[0, 1].set_title('Model Comparison: MSE (75% Layer Depth)', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # Pearson correlation
    axes[1, 0].barh(comparison_df["model"], comparison_df["pearson_r"], color='mediumseagreen')
    axes[1, 0].set_xlabel('Pearson Correlation', fontsize=11)
    axes[1, 0].set_title('Model Comparison: Pearson r (75% Layer Depth)', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # Spearman correlation
    axes[1, 1].barh(comparison_df["model"], comparison_df["spearman_r"], color='plum')
    axes[1, 1].set_xlabel('Spearman Correlation', fontsize=11)
    axes[1, 1].set_title('Model Comparison: Spearman r (75% Layer Depth)', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig("rdm_model_comparison_75pct_layer.png", dpi=300, bbox_inches='tight')
    print("Saved rdm_model_comparison_75pct_layer.png")
    plt.close()


def plot_feature_importance(models_dict, feature_names=None):
    """Plot feature importance for tree-based models."""
    rf_models = {k: v for k, v in models_dict.items() if "RandomForest" in k}
    
    if len(rf_models) == 0:
        return
    
    # Get the best RandomForest model
    best_rf = list(rf_models.values())[0]
    best_rf_name = list(rf_models.keys())[0]
    
    # Get feature importances
    importances = best_rf.feature_importances_
    
    # Get top 20 features
    top_indices = np.argsort(importances)[-20:][::-1]
    top_importances = importances[top_indices]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_indices)), top_importances, color='steelblue')
    plt.yticks(range(len(top_indices)), [f"Feature {i}" for i in top_indices])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'{best_rf_name} (75% Layer Depth) - Top 20 Feature Importances', fontsize=14)
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig("rdm_feature_importance_75pct_layer.png", dpi=300, bbox_inches='tight')
    print("Saved rdm_feature_importance_75pct_layer.png")
    plt.close()


def main():
    print("="*60)
    print("RDM Dataset Analysis (75% Layer Depth)")
    print("="*60)
    
    # Load dataset
    X, y, models, checkpoints = load_dataset("rdm_dataset_75pct_layer.pkl")
    
    # Train-test split
    print(f"\nSplitting data: 80% train, 20% test")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train and evaluate models
    print(f"\n{'='*60}")
    print("Training multiple regression models...")
    print(f"{'='*60}")
    
    models_dict, results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Results Summary (Test Set)")
    print(f"{'='*60}")
    test_results = results_df[results_df["split"] == "test"]
    print(test_results[["model", "r2", "mse", "mae", "pearson_r", "spearman_r"]].to_string(index=False))
    
    # Save results
    results_df.to_csv("rdm_model_comparison_75pct_layer.csv", index=False)
    print(f"\nSaved rdm_model_comparison_75pct_layer.csv")
    
    # Create visualizations
    print(f"\n{'='*60}")
    print("Creating visualizations...")
    print(f"{'='*60}")
    
    plot_predicted_vs_true(models_dict, X_train, X_test, y_train, y_test)
    plot_residuals(models_dict, X_test, y_test)
    plot_model_comparison(results_df)
    plot_feature_importance(models_dict)
    
    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
