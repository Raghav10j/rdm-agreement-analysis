import pickle

# Load the pickle file
with open("blimp_results_160m_step50000.pkl", "rb") as f:
    data = pickle.load(f)

# Print metadata
print("="*60)
print("BLiMP Results - Metadata")
print("="*60)
print(f"Model: {data['model']}")
print(f"Checkpoint: {data['checkpoint']}")
print(f"Timestamp: {data['timestamp']}")
print(f"Number of examples: {data['num_examples']}")
print()

# Get the 0th row
result = data['results'][3000]

# Print 0th row details
print("="*60)
print("Example 0 (0th row):")
print("="*60)
print(f"\nExample Index: {result['example_idx']}")
print(f"UID: {result['UID']}")
print(f"Field: {result.get('field', 'N/A')}")
print(f"Linguistics Term: {result.get('linguistics_term', 'N/A')}")
print()
print(f"Prefix: {result['prefix']}")
print(f"Good Sentence: {result['sentence_good']}")
print(f"Bad Sentence: {result['sentence_bad']}")
print()
print("Next Token Probabilities (after prefix):")
print(f"  P('{result['next_token_good']}') = {result['p_next_good']:.6f}")
print(f"  P('{result['next_token_bad']}') = {result['p_next_bad']:.6f}")
print()
print(f"Margin (log_good - log_bad): {result['margin']:.4f}")
print(f"Correct (margin > 0): {result['correct']}")
# print(result['representation'])
print(f"Representation shape: {result['representation'].shape}")
print("="*60)
