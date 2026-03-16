import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import re

df = pd.read_pickle("probe_dataset.pkl")

# Check available columns
print("Available columns:", df.columns.tolist())

# Group by both model and checkpoint
if "checkpoint" in df.columns:
    # Group by model and checkpoint
    grouped = df.groupby(["model", "checkpoint"])
else:
    # If checkpoint is in model name, extract it
    print("Warning: 'checkpoint' column not found. Attempting to extract from model name.")
    # Extract checkpoint from model name if present
    def extract_checkpoint(model_str):
        match = re.search(r'step(\d+)', model_str)
        return match.group(1) if match else "unknown"
    
    df["checkpoint"] = df["model"].apply(extract_checkpoint)
    grouped = df.groupby(["model", "checkpoint"])

# Store probe accuracy data for plotting
probe_results = []

print(f"\nFound {len(grouped)} model-checkpoint combinations\n")

# Train separate probe for each model-checkpoint combination
for (model, checkpoint), group_df in grouped:
    
    print("="*60)
    print(f"Model: {model}")
    print(f"Checkpoint: {checkpoint}")
    print("="*60)
    
    if len(group_df) < 10:
        print(f"  Warning: Only {len(group_df)} examples, skipping...\n")
        continue
    
    X = np.stack(group_df["representation"].values)
    y = group_df["correct"].values
    
    print(f"  Loaded {len(X)} examples")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    probe = LogisticRegression(max_iter=2000)
    probe.fit(X_train, y_train)
    
    pred = probe.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    
    print(f"  Probe accuracy: {accuracy:.4f}\n")
    
    # Store results for plotting
    probe_results.append({
        "model": model,
        "checkpoint": checkpoint,
        "accuracy": accuracy
    })

# Create probe accuracy plot
print("\n" + "="*60)
print("Creating probe accuracy plot...")
print("="*60)

if len(probe_results) > 0:
    # Create DataFrame
    df_results = pd.DataFrame(probe_results)
    
    # Extract model size and checkpoint step
    def extract_model_info(model_str):
        model_size_match = re.search(r'pythia-(\d+m)', model_str)
        model_size = model_size_match.group(1) if model_size_match else "unknown"
        return model_size
    
    def extract_checkpoint_step(checkpoint_str):
        if isinstance(checkpoint_str, str):
            match = re.search(r'step(\d+)', checkpoint_str)
            return int(match.group(1)) if match else 0
        return 0
    
    df_results['model_size'] = df_results['model'].apply(extract_model_info)
    df_results['checkpoint_step'] = df_results['checkpoint'].apply(extract_checkpoint_step)
    
    # Sort by model size and checkpoint step
    df_results = df_results.sort_values(['model_size', 'checkpoint_step'])
    
    # Create plot
    plt.figure(figsize=(10, 6))
    
    model_sizes = sorted(df_results['model_size'].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(model_sizes)))
    
    for i, model_size in enumerate(model_sizes):
        subset = df_results[df_results['model_size'] == model_size]
        plt.plot(subset['checkpoint_step'], subset['accuracy'],
                marker='o', label=f'pythia-{model_size}', color=colors[i], linewidth=2, markersize=6)
    
    plt.xlabel('Checkpoint Step', fontsize=12)
    plt.ylabel('Probe Accuracy', fontsize=12)
    plt.title('Probe Accuracy Across Training Checkpoints (Separate Probes)', fontsize=14, pad=20)
    plt.legend(title='Model Size', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("probe_accuracy_per_checkpoint.png", dpi=300, bbox_inches='tight')
    print("Probe accuracy plot saved to probe_accuracy_per_checkpoint.png")
    plt.close()
    
    # Save summary to CSV
    df_results.to_csv("probe_accuracy_per_checkpoint_summary.csv", index=False)
    print("Probe accuracy summary saved to probe_accuracy_per_checkpoint_summary.csv")
    
    # Print summary table
    print("\n" + "="*60)
    print("Summary Table")
    print("="*60)
    print(df_results[['model', 'checkpoint', 'model_size', 'checkpoint_step', 'accuracy']].to_string(index=False))
    print("="*60)
else:
    print("No probe results to plot.")
