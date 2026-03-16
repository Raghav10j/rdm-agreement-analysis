import pickle
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import re


def determine_agreement_class(sentence_good, prefix):
    """
    Determine agreement class based on the verb form in sentence_good.
    
    Args:
        sentence_good: The correct sentence
        prefix: The prefix (common part before the verb)
    
    Returns:
        label: 1 for plural verb, 0 for singular verb
    """
    # Find the next token after the prefix
    prefix = prefix.strip()
    sentence_good = sentence_good.strip()
    
    # If prefix is empty or sentence doesn't start with prefix, try to find it
    if prefix and sentence_good.startswith(prefix):
        remaining = sentence_good[len(prefix):].strip()
    else:
        # Try to find prefix in sentence
        if prefix:
            idx = sentence_good.find(prefix)
            if idx >= 0:
                remaining = sentence_good[idx + len(prefix):].strip()
            else:
                remaining = sentence_good
        else:
            remaining = sentence_good
    
    # Get the first word(s) after prefix
    words = remaining.split()
    if len(words) == 0:
        return None
    
    # Check first word and handle contractions
    first_word = words[0].lower()
    
    # Plural verbs
    plural_verbs = ['are', 'have', 'were', 'do', 'did', 'will', 'would', 
                    "aren't", "haven't", "weren't", "don't", "didn't", 
                    "won't", "wouldn't"]
    
    # Singular verbs
    singular_verbs = ['is', 'has', 'was', 'does', 'did', 'will', 'would',
                     "isn't", "hasn't", "wasn't", "doesn't", "didn't",
                     "won't", "wouldn't"]
    
    # Note: Some verbs like "did", "will", "would" can be both, but we'll prioritize
    # based on context. For simplicity, we'll check plural first.
    
    # Check for plural verbs
    if first_word in plural_verbs:
        return 1
    
    # Check for singular verbs
    if first_word in singular_verbs:
        return 0
    
    # Check if word starts with plural verb (handles cases like "are", "aren't")
    for pv in plural_verbs:
        if first_word.startswith(pv) or pv in first_word:
            return 1
    
    for sv in singular_verbs:
        if first_word.startswith(sv) or sv in first_word:
            return 0
    
    # Default: return None if we can't determine
    return None


def load_data(filepath):
    """
    Load representations and determine agreement labels from BLiMP result pickle file.
    
    Returns:
        representations: numpy array of shape (num_examples, hidden_dim)
        labels: numpy array of agreement labels (0 or 1)
        model: model name
        checkpoint: checkpoint name
    """
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    
    model = data.get("model", "unknown")
    checkpoint = data.get("checkpoint", "unknown")
    results = data.get("results", [])
    
    representations = []
    labels = []
    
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
        
        # Extract sentence data
        sentence_good = result.get("sentence_good", "")
        prefix = result.get("prefix", "")
        
        # Determine agreement class
        label = determine_agreement_class(sentence_good, prefix)
        
        if label is None:
            continue
        
        representations.append(rep)
        labels.append(label)
    
    if len(representations) == 0:
        return None, None, model, checkpoint
    
    # Stack representations
    representations = np.stack(representations)
    labels = np.array(labels)
    
    return representations, labels, model, checkpoint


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


def compute_agreement_rdm(labels):
    """
    Compute Agreement Behavior RDM.
    
    Args:
        labels: numpy array of agreement labels (0 or 1)
    
    Returns:
        rdm_beh: Agreement Behavior RDM matrix of shape (num_examples, num_examples)
    """
    # Build matrix: 0 if same label, 1 if different label
    rdm_beh = (labels[:, None] != labels[None, :]).astype(float)
    
    return rdm_beh


def compare_rdms(rdm_rep, rdm_beh):
    """
    Compare Representation RDM and Agreement Behavior RDM using Spearman correlation.
    
    Args:
        rdm_rep: Representation RDM matrix
        rdm_beh: Agreement Behavior RDM matrix
    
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
        representations, labels, model, checkpoint = load_data(filepath)
        
        if representations is None or labels is None:
            print(f"  Warning: Could not load valid data from {filename}\n")
            continue
        
        print(f"  Loaded {len(representations)} examples")
        print(f"  Plural verbs (label=1): {np.sum(labels == 1)}, Singular verbs (label=0): {np.sum(labels == 0)}")
        
        # Compute Representation RDM
        rdm_rep = compute_representation_rdm(representations)
        
        # Compute Agreement Behavior RDM
        rdm_beh = compute_agreement_rdm(labels)
        
        # Compare RDMs
        corr = compare_rdms(rdm_rep, rdm_beh)
        
        # Print results
        print(f"  Model: {model}")
        print(f"  Checkpoint: {checkpoint}")
        print(f"  Agreement RDM correlation: {corr:.4f}\n")
        
        # Store results
        results.append({
            "model": model,
            "checkpoint": checkpoint,
            "agreement_rdm_corr": corr
        })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Sort by model and checkpoint
    df['checkpoint_step'] = df['checkpoint'].apply(extract_checkpoint_step)
    df['model_size'] = df['model'].apply(extract_model_size)
    df = df.sort_values(['model', 'checkpoint_step'])
    
    # Print summary table
    print("=" * 60)
    print("Summary Table")
    print("=" * 60)
    print(df[['model', 'checkpoint', 'agreement_rdm_corr']].to_string(index=False))
    print("=" * 60)
    
    # Save to CSV
    df[['model', 'checkpoint', 'agreement_rdm_corr']].to_csv("rdm_agreement_correlation.csv", index=False)
    print("\nResults saved to rdm_agreement_correlation.csv\n")
    
    # Create visualization
    print("Creating emergence plot...")
    plt.figure(figsize=(10, 6))
    
    # Group by model size and plot
    model_sizes = sorted(df['model_size'].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(model_sizes)))
    
    for i, model_size in enumerate(model_sizes):
        subset = df[df['model_size'] == model_size].sort_values('checkpoint_step')
        plt.plot(subset['checkpoint_step'], subset['agreement_rdm_corr'],
                marker='o', label=f'pythia-{model_size}', color=colors[i], linewidth=2)
    
    plt.xlabel('Checkpoint Step', fontsize=12)
    plt.ylabel('Agreement RDM Correlation', fontsize=12)
    plt.title('Agreement Structure in Representation Space', fontsize=14, pad=20)
    plt.legend(title='Model Size', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("rdm_agreement_emergence.png", dpi=300, bbox_inches='tight')
    print("Emergence plot saved to rdm_agreement_emergence.png")
    plt.close()
    
    print("\nRDM agreement analysis complete!")


if __name__ == "__main__":
    main()
