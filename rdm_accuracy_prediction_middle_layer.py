import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import pickle
import math
import re
import os
import multiprocessing as mp
from multiprocessing import Manager, Lock
from functools import partial
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Constants
N_SAMPLES = 200
RANDOM_SEED = 42
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 1
print(f"Available GPUs: {NUM_GPUS}")

# BLiMP SVA configs
SVA_CONFIGS = [
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "distractor_agreement_relative_clause",
    "distractor_agreement_relational_noun"
]

# Pythia models (limited to first 5 for testing)
PYTHIA_MODELS = [
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m"
]


def extract_prefix(sentence_good, sentence_bad):
    """Extract common prefix from two sentences."""
    good_tokens = sentence_good.split()
    bad_tokens = sentence_bad.split()
    
    prefix_tokens = []
    for g, b in zip(good_tokens, bad_tokens):
        if g != b:
            break
        prefix_tokens.append(g)
    
    return " ".join(prefix_tokens)


def sample_blimp_examples():
    """Load BLiMP datasets and sample N examples with fixed seed."""
    print("Loading BLiMP datasets...")
    datasets = []
    for cfg in SVA_CONFIGS:
        ds = load_dataset("blimp", cfg, split="train")
        datasets.append(ds)
    
    blimp_sva = concatenate_datasets(datasets)
    print(f"Total BLiMP examples: {len(blimp_sva)}")
    
    # Sample N examples with fixed seed
    np.random.seed(RANDOM_SEED)
    indices = np.random.choice(len(blimp_sva), size=N_SAMPLES, replace=False)
    sampled = blimp_sva.select(indices)
    
    # Extract data
    examples = []
    for i in range(N_SAMPLES):
        ex = sampled[i]
        prefix = extract_prefix(ex["sentence_good"], ex["sentence_bad"])
        examples.append({
            "sentence_good": ex["sentence_good"],
            "sentence_bad": ex["sentence_bad"],
            "prefix": prefix
        })
    
    print(f"Sampled {N_SAMPLES} examples (seed={RANDOM_SEED})")
    return examples


def get_available_checkpoints(model_name):
    """Get all available checkpoints for a Pythia model."""
    try:
        from huggingface_hub import list_repo_refs
        refs = list_repo_refs(model_name, repo_type="model")
        checkpoints = []
        
        # Get all branch/tag names that look like checkpoints
        for ref in refs.branches + refs.tags:
            if ref.name.startswith("step"):
                checkpoints.append(ref.name)
        
        # Sort checkpoints by step number
        def get_step_num(ckpt):
            match = re.search(r'step(\d+)', ckpt)
            return int(match.group(1)) if match else 0
        
        checkpoints = sorted(checkpoints, key=get_step_num)
        return checkpoints
    except Exception as e:
        print(f"Warning: Could not fetch checkpoints from API: {e}")
        # Fallback: use common checkpoint pattern
        # This is a simplified list - in practice you'd want to fetch all
        common_checkpoints = [
            "step0", "step1", "step2", "step4", "step8", "step16", "step32", 
            "step64", "step128", "step256", "step512", "step1000"
        ]
        # Add every 1000 steps up to 143000
        for step in range(2000, 144000, 1000):
            common_checkpoints.append(f"step{step}")
        return common_checkpoints


def compute_agreement_accuracy(model, tokenizer, examples, device):
    """Compute agreement accuracy for N examples."""
    correct = 0
    epsilon = 1e-12
    
    for ex in examples:
        prefix = ex["prefix"]
        sentence_good = ex["sentence_good"]
        sentence_bad = ex["sentence_bad"]
        
        # Tokenize prefix
        prefix_inputs = tokenizer(prefix, return_tensors="pt")
        prefix_inputs = {k: v.to(device) for k, v in prefix_inputs.items()}
        
        with torch.no_grad():
            prefix_outputs = model(**prefix_inputs)
        
        # Get next token probabilities
        next_logits = prefix_outputs.logits[0, -1]
        next_probs = F.softmax(next_logits, dim=-1).cpu()
        
        # Find next tokens in good and bad sentences
        good_tokens = tokenizer(sentence_good, return_tensors="pt")["input_ids"][0]
        bad_tokens = tokenizer(sentence_bad, return_tensors="pt")["input_ids"][0]
        prefix_tokens = tokenizer(prefix, return_tensors="pt")["input_ids"][0]
        
        prefix_len = len(prefix_tokens)
        if prefix_len < len(good_tokens) and prefix_len < len(bad_tokens):
            next_token_good = good_tokens[prefix_len].item()
            next_token_bad = bad_tokens[prefix_len].item()
            
            p_good = next_probs[next_token_good].item()
            p_bad = next_probs[next_token_bad].item()
            
            margin = math.log(p_good + epsilon) - math.log(p_bad + epsilon)
            if margin > 0:
                correct += 1
    
    accuracy = correct / len(examples)
    return accuracy


def get_sentence_representations_middle_layer(model, tokenizer, examples, device):
    """Get mean-pooled sentence representations from middle layer (50% depth) for N examples."""
    representations = []
    layer_indices = []
    
    for ex in examples:
        sentence = ex["sentence_good"]
        
        # Tokenize full sentence
        inputs = tokenizer(sentence, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get all hidden states
        all_hidden_states = outputs.hidden_states  # List of [batch, seq_len, hidden_dim]
        
        # Calculate middle layer index (50% depth)
        num_layers = len(all_hidden_states)
        middle_layer_idx = num_layers // 2
        
        # Get middle layer hidden states
        middle_hidden_states = all_hidden_states[middle_layer_idx]  # [batch, seq_len, hidden_dim]
        
        # Mean pool over sequence length
        sentence_repr = middle_hidden_states.mean(dim=1).squeeze(0).cpu().numpy()
        representations.append(sentence_repr)
        layer_indices.append(middle_layer_idx)
    
    # Store layer info (should be same for all, but track it)
    avg_layer_idx = int(np.mean(layer_indices))
    
    return np.stack(representations), avg_layer_idx  # [N, hidden_dim], layer_index


def build_rdm(representations):
    """Build Representation Dissimilarity Matrix from sentence representations."""
    # Compute cosine similarity
    similarity = cosine_similarity(representations)
    
    # Convert to dissimilarity
    rdm = 1 - similarity
    
    return rdm


def flatten_rdm(rdm):
    """Flatten upper triangle of RDM (excluding diagonal) to feature vector."""
    N = rdm.shape[0]
    idx = np.triu_indices(N, k=1)
    features = rdm[idx]
    return features


def load_model_checkpoint(model_name, checkpoint, device):
    """Load model and tokenizer for a specific checkpoint on specified device."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=checkpoint,
        output_hidden_states=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    
    model.to(device)
    model.eval()
    
    return model, tokenizer


def process_single_task(args):
    """Worker function to process one model-checkpoint combination on a specific GPU."""
    model_name, checkpoint, gpu_id, examples = args
    
    # Set device for this process
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"
    
    try:
        # Load model
        model, tokenizer = load_model_checkpoint(model_name, checkpoint, device)
        
        # Compute agreement accuracy
        accuracy = compute_agreement_accuracy(model, tokenizer, examples, device)
        
        # Get sentence representations from middle layer
        representations, layer_idx = get_sentence_representations_middle_layer(model, tokenizer, examples, device)
        
        # Build RDM
        rdm = build_rdm(representations)
        
        # Flatten RDM to features
        features = flatten_rdm(rdm)
        
        # Clear memory
        del model
        del tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return {
            "model": model_name,
            "checkpoint": checkpoint,
            "features": features,
            "accuracy": accuracy,
            "layer_index": layer_idx,
            "success": True
        }
    except Exception as e:
        print(f"Error processing {model_name} {checkpoint} on GPU {gpu_id}: {e}")
        return {
            "model": model_name,
            "checkpoint": checkpoint,
            "features": None,
            "accuracy": None,
            "layer_index": None,
            "success": False,
            "error": str(e)
        }


def save_progress(dataset_rows, filename="rdm_dataset_partial_middle_layer.pkl", lock=None):
    """Save partial progress to file (thread-safe)."""
    if len(dataset_rows) == 0:
        return
    
    # Filter out failed results
    valid_rows = [r for r in dataset_rows if r.get("success", True) and r.get("features") is not None]
    if len(valid_rows) == 0:
        return
    
    df = pd.DataFrame(valid_rows)
    X = np.stack(df["features"].values)
    y = df["accuracy"].values
    
    dataset_dict = {
        "features": X,
        "accuracy": y,
        "model": df["model"].values,
        "checkpoint": df["checkpoint"].values,
        "layer_index": df["layer_index"].values if "layer_index" in df.columns else None
    }
    
    if lock:
        lock.acquire()
    try:
        with open(filename, "wb") as f:
            pickle.dump(dataset_dict, f)
        print(f"  [Progress saved: {len(valid_rows)} samples]")
    finally:
        if lock:
            lock.release()


def main():
    print("="*60)
    print("RDM-Based Accuracy Prediction Experiment (Middle Layer)")
    print(f"Using {NUM_GPUS} GPUs for parallel processing")
    print("="*60)
    
    # Step 1: Sample BLiMP examples
    examples = sample_blimp_examples()
    
    # Step 2: Generate all task combinations
    print(f"\n{'='*60}")
    print("Generating task list...")
    print(f"{'='*60}")
    
    all_tasks = []
    for model_name in PYTHIA_MODELS:
        checkpoints = get_available_checkpoints(model_name)
        print(f"{model_name}: {len(checkpoints)} checkpoints")
        for checkpoint in checkpoints:
            all_tasks.append((model_name, checkpoint))
    
    print(f"\nTotal tasks: {len(all_tasks)}")
    
    # Shuffle tasks for better load balancing
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(all_tasks)
    
    # Assign GPU IDs to tasks (round-robin)
    tasks_with_gpu = []
    for i, (model_name, checkpoint) in enumerate(all_tasks):
        gpu_id = i % NUM_GPUS
        tasks_with_gpu.append((model_name, checkpoint, gpu_id, examples))
    
    print(f"Distributing tasks across {NUM_GPUS} GPUs...")
    
    # Step 3: Process tasks in parallel
    print(f"\n{'='*60}")
    print("Processing tasks in parallel...")
    print(f"{'='*60}")
    
    # Use multiprocessing pool with progress saving
    num_workers = min(NUM_GPUS, len(tasks_with_gpu))
    manager = Manager()
    dataset_rows_shared = manager.list()
    all_results = manager.list()
    save_lock = manager.Lock()
    
    def collect_result(result):
        """Callback to collect results and save progress periodically."""
        all_results.append(result)
        if result.get("success", False) and result.get("features") is not None:
            dataset_rows_shared.append(result)
            # Save progress every 10 completed tasks
            if len(dataset_rows_shared) % 10 == 0:
                save_progress(list(dataset_rows_shared), lock=save_lock)
    
    with mp.Pool(processes=num_workers) as pool:
        # Process tasks and collect results
        for result in tqdm(
            pool.imap(process_single_task, tasks_with_gpu),
            total=len(tasks_with_gpu),
            desc="Processing"
        ):
            collect_result(result)
    
    # Final collection and save
    dataset_rows = list(dataset_rows_shared)
    all_results_list = list(all_results)
    failed = [r for r in all_results_list if not r.get("success", False)]
    
    # Final progress save
    save_progress(dataset_rows, lock=save_lock)
    
    print(f"\nCompleted: {len(dataset_rows)} successful, {len(failed)} failed")
    
    # Step 3: Build dataset
    print(f"\n{'='*60}")
    print(f"Building dataset from {len(dataset_rows)} samples")
    print(f"{'='*60}")
    
    # Create DataFrame
    df = pd.DataFrame(dataset_rows)
    
    # Extract features into numpy array
    X = np.stack(df["features"].values)
    y = df["accuracy"].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # Get layer information
    layer_indices = df["layer_index"].values if "layer_index" in df.columns else None
    if layer_indices is not None:
        print(f"Middle layer indices used: {np.unique(layer_indices)}")
    
    # Save dataset
    dataset_dict = {
        "features": X,
        "accuracy": y,
        "model": df["model"].values,
        "checkpoint": df["checkpoint"].values,
        "layer_index": layer_indices,
        "layer_type": "middle_layer_50pct"
    }
    
    with open("rdm_dataset_middle_layer.pkl", "wb") as f:
        pickle.dump(dataset_dict, f)
    print("Saved rdm_dataset_middle_layer.pkl")
    
    # Step 4: Train regression model
    print(f"\n{'='*60}")
    print("Training Ridge Regression")
    print(f"{'='*60}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train Ridge regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    
    # Predict
    y_pred_train = ridge.predict(X_train)
    y_pred_test = ridge.predict(X_test)
    
    # Evaluate
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    spearman_train, _ = spearmanr(y_train, y_pred_train)
    spearman_test, _ = spearmanr(y_test, y_pred_test)
    mse_train = mean_squared_error(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    
    print(f"\nTrain Results:")
    print(f"  R²: {r2_train:.4f}")
    print(f"  Spearman r: {spearman_train:.4f}")
    print(f"  MSE: {mse_train:.4f}")
    
    print(f"\nTest Results:")
    print(f"  R²: {r2_test:.4f}")
    print(f"  Spearman r: {spearman_test:.4f}")
    print(f"  MSE: {mse_test:.4f}")
    
    # Save results
    results_df = pd.DataFrame({
        "split": ["train", "test"],
        "r2": [r2_train, r2_test],
        "spearman_r": [spearman_train, spearman_test],
        "mse": [mse_train, mse_test],
        "layer_type": ["middle_layer_50pct", "middle_layer_50pct"]
    })
    results_df.to_csv("regression_results_middle_layer.csv", index=False)
    print("\nSaved regression_results_middle_layer.csv")
    
    # Step 5: Visualizations
    print(f"\n{'='*60}")
    print("Creating visualizations")
    print(f"{'='*60}")
    
    # Plot 1: Predicted vs True (Test set)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred_test, alpha=0.6, s=50)
    
    # Add diagonal line
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    
    plt.xlabel('True Accuracy', fontsize=12)
    plt.ylabel('Predicted Accuracy', fontsize=12)
    plt.title(f'RDM-Based Accuracy Prediction (Middle Layer)\nTest Set: R² = {r2_test:.4f}, Spearman r = {spearman_test:.4f}', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("predicted_accuracy_vs_true_accuracy_middle_layer.png", dpi=300, bbox_inches='tight')
    print("Saved predicted_accuracy_vs_true_accuracy_middle_layer.png")
    plt.close()
    
    # Plot 2: Scatter plot (same as above, alternative name)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred_test, alpha=0.6, s=50)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    plt.xlabel('True Accuracy', fontsize=12)
    plt.ylabel('Predicted Accuracy', fontsize=12)
    plt.title(f'Accuracy Prediction from RDM Geometry (Middle Layer)\nR² = {r2_test:.4f}', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("accuracy_prediction_scatter_middle_layer.png", dpi=300, bbox_inches='tight')
    print("Saved accuracy_prediction_scatter_middle_layer.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print("Experiment complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Set multiprocessing start method (required for CUDA)
    mp.set_start_method('spawn', force=True)
    main()
