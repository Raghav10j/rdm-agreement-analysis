import pickle
import glob
import pandas as pd

files = glob.glob("blimp_results_*.pkl")

rows = []

for f in files:
    with open(f, "rb") as fp:
        data = pickle.load(fp)

    model = data["model"]
    checkpoint = data["checkpoint"]

    for r in data["results"]:
        rows.append({
            "representation": r["representation"],
            "margin": r["margin"],
            "correct": r["correct"],
            "UID": r["UID"],
            "model": model,
            "checkpoint": checkpoint
        })

df = pd.DataFrame(rows)

print("Total datapoints:", len(df))
print(df.head())

df.to_pickle("probe_dataset.pkl")