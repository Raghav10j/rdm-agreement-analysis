from datasets import load_dataset
from datasets import concatenate_datasets


def extract_prefix(sentence_good, sentence_bad):
    good_tokens = sentence_good.split()
    bad_tokens = sentence_bad.split()

    prefix_tokens = []

    for g, b in zip(good_tokens, bad_tokens):
        if g != b:
            break
        prefix_tokens.append(g)

    return " ".join(prefix_tokens)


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

print(blimp_sva)

# Display first 5 examples
print("\nFirst 5 examples:")
for i in range(5):
    print(f"\nExample {i+1}:")
    print(blimp_sva[i])