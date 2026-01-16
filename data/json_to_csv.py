import json
import pandas as pd

# Replace with the local path of the JSON you downloaded
json_path = "/Users/priyanshuari/Fraud Detection Model/data/10.json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# The main records might be under "releases" (OCDS standard)
records = data.get("releases", data.get("records", []))

print(f"Total records found: {len(records)}")

# Flatten JSON into tabular
df = pd.json_normalize(records)

# View top columns
print(df.columns[:50])

# KEEP only useful columns (example set you can expand)
keep_cols = [
    "id",
    "date",
    "tender.id",
    "tender.value.amount",
    "tender.value.currency",
    "tender.status",
    "tender.procurementMethod",
    "buyer.name",
    "awards",
]

# Some nested fields need extra normalization
# Split out award details separately
if "awards" in df.columns:
    awards_df = pd.json_normalize(
        df["awards"].explode().dropna().tolist()
    )
    awards_df.columns = ["award." + c for c in awards_df.columns]
else:
    awards_df = pd.DataFrame()

# Merge awards data if available
df_final = pd.concat([df, awards_df], axis=1)

# Filter down to columns you want
df_final = df_final[
    [c for c in df_final.columns if c in keep_cols or "award." in c]
]

df_final.head()

# Save to CSV
df_final.to_csv("eu_procurement_flat2.csv", index=False)
print("Saved flattened CSV as eu_procurement_flat.csv")
