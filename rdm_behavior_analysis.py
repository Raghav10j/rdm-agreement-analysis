import pickle
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import re


def load_data(filepath):
    """
    Load representations and margins from BLiMP result pickle file.
    
    Returns:
        representations: numpy array of shape (num_examples, hidden_dim)
        margins: numpy array of shape (num_examples,)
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
    
    # Stack representations
    representations = np.stack(representations)
    margins = np.array(margins)
    
    return representations, margins, model, checkpoint


def compute_representation_rdm(representations):
    """
    Compute Representation RDM using cosine distance.
    
    Args:
        representations: numpy array of shape (num_examples, hidden_dim)
    
    Returns:
        rdm_rep: Representation RDM matrix of shape (num_examples, num_examples)
    """
    # Compute cosine similarity
    similarity = cosine_similarity(representations)
    
    # Convert to distance (dissimilarity)
    rdm_rep = 1 - similarity
    
    return rdm_rep


def compute_behavior_rdm(margins):
    """
    Compute Behavior RDM using absolute difference in margins.
    
    Args:
        margins: numpy array of shape (num_examples,)
    
    Returns:
        rdm_beh: Behavior RDM matrix of shape (num_examples, num_examples)
    """
    # Compute absolute difference matrix
    rdm_beh = np.abs(margins[:, None] - margins[None, :])
    
    return rdm_beh


def compare_rdms(rdm_rep, rdm_beh):
    """
    Compare Representation RDM and Behavior RDM using Spearman correlation.
    
    Args:
        rdm_rep: Representation RDM matrix
        rdm_beh: Behavior RDM matrix
    
    Returns:
        correlation: Spearman correlation coefficient
    """
    # Extract upper triangle (excluding diagonal)
    idx = np.triu_indices_from(rdm_rep, k=1)
    
    vec_rep = rdm_rep[idx]
    vec_beh = rdm_beh[idx]
    
    # Compute Spearman correlation
    corr, _ = spearmanr(vec_rep, vec_beh)
    
    return corr


def extract_checkpoint_step(checkpoint):
    """
    Extract step number from checkpoint string.
    Example: "step10000" -> 10000
    """
    match = re.search(r'step(\d+)', checkpoint)
    if match:
        return int(match.group(1))
    return 0


def extract_model_size(model_name):
    """
    Extract model size from model name.
    Example: "EleutherAI/pythia-70m" -> "70m"
    """
    match = re.search(r'pythia-(\d+m)', model_name)
    if match:
        return match.group(1)
    return "unknown"


def main():
    # Find all BLiMP result files
    result_files = sorted(glob.glob("blimp_results_*.pkl"))
    
    if len(result_files) == 0:
        print("No BLiMP result files found!")
        return
    
    print(f"Found {len(result_files)} result files to process.\n")
    
    # Store results
    results = []
    
    # Process each file
    for filepath in result_files:
        filename = filepath.split("/")[-1]
        print(f"Processing: {filename}")
        
        # Load data
        representations, margins, model, checkpoint = load_data(filepath)
        
        if representations is None or margins is None:
            print(f"  Warning: Could not load valid data from {filename}\n")
            continue
        
        print(f"  Loaded {len(representations)} examples")
        
        # Compute Representation RDM
        rdm_rep = compute_representation_rdm(representations)
        
        # Compute Behavior RDM
        rdm_beh = compute_behavior_rdm(margins)
        
        # Compare RDMs
        corr = compare_rdms(rdm_rep, rdm_beh)
        
        # Print results
        print(f"  Model: {model}")
        print(f"  Checkpoint: {checkpoint}")
        print(f"  Representation–Behavior correlation: {corr:.4f}\n")
        
        # Store results
        results.append({
            "model": model,
            "checkpoint": checkpoint,
            "rdm_behavior_corr": corr
        })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    print("=" * 60)
    print("Summary Table")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60)
    
    # Save to CSV
    df.to_csv("rdm_behavior_correlation.csv", index=False)
    print("\nResults saved to rdm_behavior_correlation.csv\n")
    
    # Prepare data for plotting
    df['checkpoint_step'] = df['checkpoint'].apply(extract_checkpoint_step)
    df['model_size'] = df['model'].apply(extract_model_size)
    
    # Sort by checkpoint step for plotting
    df = df.sort_values('checkpoint_step')
    
    # Create emergence plot
    print("Creating emergence plot...")
    plt.figure(figsize=(10, 6))
    
    # Group by model size and plot
    model_sizes = sorted(df['model_size'].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(model_sizes)))
    
    for i, model_size in enumerate(model_sizes):
        subset = df[df['model_size'] == model_size]
        plt.plot(subset['checkpoint_step'], subset['rdm_behavior_corr'],
                marker='o', label=f'pythia-{model_size}', color=colors[i], linewidth=2)
    
    plt.xlabel('Checkpoint Step', fontsize=12)
    plt.ylabel('RDM–Behavior Correlation', fontsize=12)
    plt.title('Emergence of Agreement Structure in Representation Space', fontsize=14, pad=20)
    plt.legend(title='Model Size', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("rdm_behavior_emergence.png", dpi=300, bbox_inches='tight')
    print("Emergence plot saved to rdm_behavior_emergence.png")
    plt.close()
    
    print("\nRDM behavior analysis complete!")


if __name__ == "__main__":
    main()
