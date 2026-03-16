from model_utils import load_pythia
import torch
import torch.nn.functional as F
from datasets import load_dataset, concatenate_datasets
from dataset_blimp import extract_prefix
import pickle
from datetime import datetime
import math
import matplotlib.pyplot as plt
import re
import pandas as pd
import numpy as np


def process_blimp_example(model, tokenizer, example):
    
    prefix = example["prefix"]
    good = example["sentence_good"]
    bad = example["sentence_bad"]

    inputs = tokenizer(prefix, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.hidden_states
    prefix_vec = hidden_states[-1][0, -1].cpu().numpy()
    
    # Get probabilities of next words after prefix
    next_logits = outputs.logits[0, -1]  # Last token logits after prefix
    next_probs = F.softmax(next_logits, dim=-1).cpu()
    
    # Tokenize good and bad sentences to find next tokens
    good_tokens = tokenizer(good, return_tensors="pt")["input_ids"][0]
    bad_tokens = tokenizer(bad, return_tensors="pt")["input_ids"][0]
    prefix_tokens = tokenizer(prefix, return_tensors="pt")["input_ids"][0]
    
    # Find the next token after prefix in each sentence
    prefix_len = len(prefix_tokens)
    if prefix_len < len(good_tokens):
        next_token_good = good_tokens[prefix_len].item()
        next_token_good_text = tokenizer.decode([next_token_good])
    else:
        next_token_good = None
        next_token_good_text = ""
    
    if prefix_len < len(bad_tokens):
        next_token_bad = bad_tokens[prefix_len].item()
        next_token_bad_text = tokenizer.decode([next_token_bad])
    else:
        next_token_bad = None
        next_token_bad_text = ""
    
    # Get probabilities
    p_next_good = next_probs[next_token_good].item() if next_token_good is not None else 0.0
    p_next_bad = next_probs[next_token_bad].item() if next_token_bad is not None else 0.0

    # Compute margin from next-token probabilities
    epsilon = 1e-12
    margin = math.log(p_next_good + epsilon) - math.log(p_next_bad + epsilon)
    correct = int(margin > 0)

    return {
        "representation": prefix_vec,
        "margin": margin,
        "correct": correct,
        "UID": example.get("UID", ""),
        "p_next_good": p_next_good,
        "p_next_bad": p_next_bad,
        "next_token_good": next_token_good_text,
        "next_token_bad": next_token_bad_text
    }


# Load dataset
sva_configs = [
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "distractor_agreement_relative_clause",
    "distractor_agreement_relational_noun"
]

datasets = []
for cfg in sva_configs:
    ds = load_dataset("blimp", cfg, split="train")
    datasets.append(ds)

blimp_sva = concatenate_datasets(datasets)
blimp_sva = blimp_sva.map(lambda x: {
    "prefix": extract_prefix(x["sentence_good"], x["sentence_bad"])
})

# Define models and checkpoints
models = [
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m"
]

checkpoints = [
    "step0",
    "step1000",
    "step5000",
    "step10000",
    "step50000",
    "step143000"
]

total_examples = len(blimp_sva)
print(f"Total examples in dataset: {total_examples}")

# Store accuracy data for plotting
accuracy_data = []

# Process each model and checkpoint combination
for model_name in models:
    for checkpoint in checkpoints:
        # Extract model size from model name (e.g., "14m" from "EleutherAI/pythia-14m")
        model_size = model_name.split("/")[-1].split("-")[-1]  # Gets "14m", "31m", etc.
        
        print(f"\n{'='*60}")
        print(f"Processing: {model_name} - {checkpoint}")
        print(f"{'='*60}")
        
        # Load model and tokenizer
        model, tokenizer = load_pythia(model_name, checkpoint=checkpoint)
        
        # Process entire training dataset
        results = []
        
        for i in range(total_examples):
            example = blimp_sva[i]
            if (i + 1) % 100 == 0 or i == 0:
                print(f"Processing example {i+1}/{total_examples}...")
            result = process_blimp_example(model, tokenizer, example)
            
            # Add example index and original data to result
            result["example_idx"] = i
            result["prefix"] = example["prefix"]
            result["sentence_good"] = example["sentence_good"]
            result["sentence_bad"] = example["sentence_bad"]
            result["field"] = example.get("field", "")
            result["linguistics_term"] = example.get("linguistics_term", "")
            
            # Debug prints for first few examples (only for first model/checkpoint)
            if model_name == models[0] and checkpoint == checkpoints[0] and i < 3:
                print("Prefix:", result["prefix"])
                print("Next good token:", result["next_token_good"])
                print("Next bad token:", result["next_token_bad"])
                print()
            
            results.append(result)
        
        # Save results
        output_data = {
            "model": model_name,
            "checkpoint": checkpoint,
            "timestamp": datetime.now().isoformat(),
            "num_examples": len(results),
            "results": results
        }
        
        output_file = f"blimp_results_{model_size}_{checkpoint}.pkl"
        with open(output_file, "wb") as f:
            pickle.dump(output_data, f)
        
        accuracy = sum(r['correct'] for r in results) / len(results) * 100
        print(f"\nResults saved to {output_file}")
        print(f"Processed {len(results)} examples")
        print(f"Accuracy: {accuracy:.1f}%")
        
        # Store accuracy data for plotting
        accuracy_data.append({
            "model": model_name,
            "checkpoint": checkpoint,
            "model_size": model_size,
            "accuracy": accuracy
        })
        
        # Clear model from memory
        del model
        del tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Create accuracy plot
print("\n" + "="*60)
print("Creating accuracy plot...")
print("="*60)

if len(accuracy_data) > 0:
    # Create DataFrame
    df = pd.DataFrame(accuracy_data)
    
    # Extract checkpoint step numbers
    def extract_checkpoint_step(checkpoint_str):
        match = re.search(r'step(\d+)', checkpoint_str)
        if match:
            return int(match.group(1))
        return 0
    
    df['checkpoint_step'] = df['checkpoint'].apply(extract_checkpoint_step)
    df = df.sort_values(['model_size', 'checkpoint_step'])
    
    # Create plot
    plt.figure(figsize=(10, 6))
    
    # Group by model size and plot
    model_sizes = sorted(df['model_size'].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(model_sizes)))
    
    for i, model_size in enumerate(model_sizes):
        subset = df[df['model_size'] == model_size]
        plt.plot(subset['checkpoint_step'], subset['accuracy'],
                marker='o', label=f'pythia-{model_size}', color=colors[i], linewidth=2, markersize=6)
    
    plt.xlabel('Checkpoint Step', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Subject-Verb Agreement Accuracy Across Training', fontsize=14, pad=20)
    plt.legend(title='Model Size', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("blimp_accuracy_emergence.png", dpi=300, bbox_inches='tight')
    print("Accuracy plot saved to blimp_accuracy_emergence.png")
    plt.close()
    
    # Save summary to CSV
    df_summary = df[['model', 'checkpoint', 'model_size', 'checkpoint_step', 'accuracy']].copy()
    df_summary.to_csv("blimp_accuracy_summary.csv", index=False)
    print("Accuracy summary saved to blimp_accuracy_summary.csv")
else:
    print("No accuracy data to plot.")