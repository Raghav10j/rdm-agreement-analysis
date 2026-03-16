import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import re

df = pd.read_pickle("probe_dataset.pkl")

models = df["model"].unique()

# Store probe accuracy data for plotting
probe_results = []

for model in models:

    print("\n==============================")
    print("Model:", model)

    sub = df[df["model"] == model]

    X = np.stack(sub["representation"].values)
    y = sub["correct"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

probe = LogisticRegression(max_iter=2000)
probe.fit(X_train, y_train)

pred = probe.predict(X_test)
    accuracy = accuracy_score(y_test, pred)

    print("Probe accuracy:", accuracy)
    
    # Store results for plotting
    probe_results.append({
        "model": model,
        "accuracy": accuracy
    })

# Create probe accuracy plot
print("\n" + "="*60)
print("Creating probe accuracy plot...")
print("="*60)

if len(probe_results) > 0:
    # Create DataFrame
    df_results = pd.DataFrame(probe_results)
    
    # Extract model size and checkpoint if available
    def extract_model_info(model_str):
        # Try to extract model size and checkpoint from model string
        # Example: "EleutherAI/pythia-70m" or "EleutherAI/pythia-70m-step10000"
        model_size_match = re.search(r'pythia-(\d+m)', model_str)
        checkpoint_match = re.search(r'step(\d+)', model_str)
        
        model_size = model_size_match.group(1) if model_size_match else "unknown"
        checkpoint_step = int(checkpoint_match.group(1)) if checkpoint_match else 0
        
        return model_size, checkpoint_step
    
    df_results['model_size'] = df_results['model'].apply(lambda x: extract_model_info(x)[0])
    df_results['checkpoint_step'] = df_results['model'].apply(lambda x: extract_model_info(x)[1])
    
    # Check if we have checkpoint information
    has_checkpoints = df_results['checkpoint_step'].sum() > 0
    
    if has_checkpoints:
        # Group by model size and plot across checkpoints
        df_results = df_results.sort_values(['model_size', 'checkpoint_step'])
        
        plt.figure(figsize=(10, 6))
        
        model_sizes = sorted(df_results['model_size'].unique())
        colors = plt.cm.viridis(np.linspace(0, 1, len(model_sizes)))
        
        for i, model_size in enumerate(model_sizes):
            subset = df_results[df_results['model_size'] == model_size]
            plt.plot(subset['checkpoint_step'], subset['accuracy'],
                    marker='o', label=f'pythia-{model_size}', color=colors[i], linewidth=2, markersize=6)
        
        plt.xlabel('Checkpoint Step', fontsize=12)
        plt.ylabel('Probe Accuracy', fontsize=12)
        plt.title('Probe Accuracy Across Training Checkpoints', fontsize=14, pad=20)
        plt.legend(title='Model Size', fontsize=10)
        plt.grid(True, alpha=0.3)
    else:
        # Simple bar chart for distinct models
        df_results = df_results.sort_values('accuracy', ascending=False)
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(df_results)), df_results['accuracy'], 
                      color=plt.cm.viridis(np.linspace(0, 1, len(df_results))))
        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Probe Accuracy', fontsize=12)
        plt.title('Probe Accuracy Across Models', fontsize=14, pad=20)
        plt.xticks(range(len(df_results)), df_results['model'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (bar, acc) in enumerate(zip(bars, df_results['accuracy'])):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig("probe_accuracy_plot.png", dpi=300, bbox_inches='tight')
    print("Probe accuracy plot saved to probe_accuracy_plot.png")
    plt.close()
    
    # Save summary to CSV
    df_results.to_csv("probe_accuracy_summary.csv", index=False)
    print("Probe accuracy summary saved to probe_accuracy_summary.csv")
else:
    print("No probe results to plot.")