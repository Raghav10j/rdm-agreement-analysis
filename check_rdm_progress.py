import pickle
import os
import glob

# Check for both complete and partial datasets
filename = None
if os.path.exists("rdm_dataset.pkl"):
    filename = "rdm_dataset.pkl"
    print("Found rdm_dataset.pkl (complete dataset)")
elif os.path.exists("rdm_dataset_partial.pkl"):
    filename = "rdm_dataset_partial.pkl"
    print("Found rdm_dataset_partial.pkl (partial progress)")

if filename:
    with open(filename, "rb") as f:
        data = pickle.load(f)
    
    n_samples = len(data["accuracy"])
    print(f"\nProcessed samples: {n_samples}")
    print(f"\nModels processed:")
    
    models = set(data["model"])
    for model in sorted(models):
        model_samples = sum(1 for m in data["model"] if m == model)
        print(f"  {model}: {model_samples} checkpoints")
    
    print(f"\nTotal unique models: {len(models)}")
    print(f"Total checkpoints: {n_samples}")
    
    # Show first few entries
    print(f"\nFirst 5 entries:")
    for i in range(min(5, n_samples)):
        print(f"  {i+1}. {data['model'][i]} - {data['checkpoint'][i]} - accuracy: {data['accuracy'][i]:.4f}")
    
    # Show last few entries
    if n_samples > 5:
        print(f"\nLast 5 entries:")
        for i in range(max(0, n_samples-5), n_samples):
            print(f"  {i+1}. {data['model'][i]} - {data['checkpoint'][i]} - accuracy: {data['accuracy'][i]:.4f}")
else:
    print("No dataset files found (rdm_dataset.pkl or rdm_dataset_partial.pkl).")
    print("The script may not have started processing yet.")
