import pickle
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_representations(filepath):
    """
    Load representations from BLiMP result pickle file.
    
    Returns:
        representations: numpy array of shape (num_examples, hidden_dim)
        model: model name
        checkpoint: checkpoint name
    """
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    
    model = data.get("model", "unknown")
    checkpoint = data.get("checkpoint", "unknown")
    results = data.get("results", [])
    
    representations = []
    
    for result in results:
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
        
        representations.append(rep)
    
    if len(representations) == 0:
        return None, model, checkpoint
    
    # Stack representations
    representations = np.stack(representations)
    
    return representations, model, checkpoint


def compute_rdm(representations):
    """
    Compute Representational Dissimilarity Matrix (RDM).
    
    Args:
        representations: numpy array of shape (num_examples, hidden_dim)
    
    Returns:
        rdm: RDM matrix of shape (num_examples, num_examples)
    """
    # Compute cosine similarity
    similarity = cosine_similarity(representations)
    
    # Convert to distance (dissimilarity)
    rdm = 1 - similarity
    
    return rdm


def compare_rdms(rdm1, rdm2):
    """
    Compare two RDMs using Spearman correlation.
    
    Args:
        rdm1, rdm2: RDM matrices
    
    Returns:
        correlation: Spearman correlation coefficient
    """
    # Extract upper triangle (excluding diagonal)
    vec1 = rdm1[np.triu_indices_from(rdm1, k=1)]
    vec2 = rdm2[np.triu_indices_from(rdm2, k=1)]
    
    # Compute Spearman correlation
    corr, _ = spearmanr(vec1, vec2)
    
    return corr


def extract_model_info(filename):
    """
    Extract model size and checkpoint from filename.
    Example: blimp_results_70m_step10000.pkl -> ("70m", "step10000")
    """
    basename = os.path.basename(filename)
    # Remove .pkl extension
    basename = basename.replace("blimp_results_", "").replace(".pkl", "")
    # Split by underscore
    parts = basename.split("_")
    if len(parts) >= 2:
        model_size = parts[0]
        checkpoint = "_".join(parts[1:])
        return model_size, checkpoint
    return None, None


def visualize_representations(representations, margins=None, correct=None, 
                             method='pca', save_path=None):
    """
    Visualize representations using PCA or t-SNE.
    
    Args:
        representations: numpy array of shape (num_examples, hidden_dim)
        margins: array of margins for coloring (optional)
        correct: array of correctness labels for coloring (optional)
        method: 'pca' or 'tsne'
        save_path: path to save figure (optional)
    """
    # Reduce to 2D
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        coords = reducer.fit_transform(representations)
        title = "PCA Visualization"
    elif method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        coords = reducer.fit_transform(representations)
        title = "t-SNE Visualization"
    else:
        raise ValueError("Method must be 'pca' or 'tsne'")
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot colored by margin
    if margins is not None:
        scatter1 = axes[0].scatter(coords[:, 0], coords[:, 1], 
                                  c=margins, cmap='coolwarm', alpha=0.6)
        axes[0].set_title(f"{title} - Colored by Margin")
        axes[0].set_xlabel("Component 1")
        axes[0].set_ylabel("Component 2")
        plt.colorbar(scatter1, ax=axes[0], label='Margin')
    
    # Plot colored by correctness
    if correct is not None:
        scatter2 = axes[1].scatter(coords[:, 0], coords[:, 1], 
                                  c=correct, cmap='RdYlGn', alpha=0.6)
        axes[1].set_title(f"{title} - Colored by Correctness")
        axes[1].set_xlabel("Component 1")
        axes[1].set_ylabel("Component 2")
        plt.colorbar(scatter2, ax=axes[1], label='Correct (1) / Incorrect (0)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.close()


def main():
    # Find all BLiMP result files
    result_files = sorted(glob.glob("blimp_results_*.pkl"))
    
    if len(result_files) == 0:
        print("No BLiMP result files found!")
        return
    
    print(f"Found {len(result_files)} result files to process.\n")
    
    # Store RDMs and metadata
    rdms = {}
    model_info = {}
    
    # Step 1: Load representations and compute RDMs
    print("Computing RDMs...")
    for filepath in result_files:
        filename = os.path.basename(filepath)
        model_size, checkpoint = extract_model_info(filepath)
        
        if model_size is None:
            print(f"  Warning: Could not parse filename {filename}")
            continue
        
        print(f"  Processing: {filename}")
        
        # Load representations
        representations, model, checkpoint_from_data = load_representations(filepath)
        
        if representations is None:
            print(f"    Warning: Could not load representations from {filename}")
            continue
        
        print(f"    Loaded {len(representations)} examples with dimension {representations.shape[1]}")
        
        # Compute RDM
        rdm = compute_rdm(representations)
        
        # Store RDM
        key = f"{model_size}_{checkpoint}"
        rdms[key] = rdm
        model_info[key] = {
            "model": model,
            "checkpoint": checkpoint,
            "model_size": model_size,
            "num_examples": len(representations)
        }
        
        # Save RDM
        rdm_filename = f"rdm_{model_size}_{checkpoint}.npy"
        np.save(rdm_filename, rdm)
        print(f"    Saved RDM to {rdm_filename}")
    
    print(f"\nComputed {len(rdms)} RDMs.\n")
    
    # Step 2: Compare RDMs and build similarity table
    print("Comparing RDMs...")
    similarity_results = []
    keys = sorted(rdms.keys())
    
    for i, key1 in enumerate(keys):
        for key2 in keys[i+1:]:
            rdm1 = rdms[key1]
            rdm2 = rdms[key2]
            
            # Compare RDMs
            similarity = compare_rdms(rdm1, rdm2)
            
            # Format model names
            model_a = f"pythia-{model_info[key1]['model_size']}-{model_info[key1]['checkpoint']}"
            model_b = f"pythia-{model_info[key2]['model_size']}-{model_info[key2]['checkpoint']}"
            
            similarity_results.append({
                "model_A": model_a,
                "model_B": model_b,
                "rdm_similarity": similarity
            })
            
            print(f"  {model_a} vs {model_b}: {similarity:.4f}")
    
    # Create similarity DataFrame
    df_similarity = pd.DataFrame(similarity_results)
    df_similarity.to_csv("rdm_similarity_table.csv", index=False)
    print(f"\nSimilarity table saved to rdm_similarity_table.csv\n")
    
    # Step 3: Create heatmap
    print("Creating heatmap...")
    n = len(keys)
    similarity_matrix = np.eye(n)  # Initialize with identity (self-similarity = 1.0)
    
    # Fill similarity matrix
    for i, key1 in enumerate(keys):
        for j, key2 in enumerate(keys):
            if i == j:
                similarity_matrix[i, j] = 1.0
            elif i < j:
                # Find similarity from table
                model_a = f"pythia-{model_info[key1]['model_size']}-{model_info[key1]['checkpoint']}"
                model_b = f"pythia-{model_info[key2]['model_size']}-{model_info[key2]['checkpoint']}"
                
                match = df_similarity[
                    ((df_similarity["model_A"] == model_a) & (df_similarity["model_B"] == model_b)) |
                    ((df_similarity["model_A"] == model_b) & (df_similarity["model_B"] == model_a))
                ]
                
                if len(match) > 0:
                    similarity_matrix[i, j] = match.iloc[0]["rdm_similarity"]
                    similarity_matrix[j, i] = match.iloc[0]["rdm_similarity"]
    
    # Create labels
    labels = [f"pythia-{model_info[k]['model_size']}-{model_info[k]['checkpoint']}" 
              for k in keys]
    
    # Create heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, annot=True, fmt='.3f', cmap='viridis',
                xticklabels=labels, yticklabels=labels,
                square=True, cbar_kws={'label': 'RDM Similarity (Spearman r)'})
    plt.title('RDM Similarity Matrix Across Models/Checkpoints', fontsize=14, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("rdm_similarity_heatmap.png", dpi=300, bbox_inches='tight')
    print("Heatmap saved to rdm_similarity_heatmap.png\n")
    plt.close()
    
    # Step 4: Optional visualization for first model/checkpoint
    print("Creating optional visualization for first model/checkpoint...")
    if len(result_files) > 0:
        first_file = result_files[0]
        representations, model, checkpoint = load_representations(first_file)
        
        if representations is not None:
            # Load margins and correctness
            with open(first_file, "rb") as f:
                data = pickle.load(f)
            
            margins = [r.get("margin", 0) for r in data.get("results", [])]
            correct = [r.get("correct", 0) for r in data.get("results", [])]
            
            margins = np.array(margins)
            correct = np.array(correct)
            
            # Create visualization
            model_size, checkpoint_name = extract_model_info(first_file)
            vis_path = f"representation_visualization_{model_size}_{checkpoint_name}.png"
            visualize_representations(representations, margins=margins, 
                                    correct=correct, method='pca', save_path=vis_path)
    
    print("\nRDM analysis complete!")


if __name__ == "__main__":
    main()
