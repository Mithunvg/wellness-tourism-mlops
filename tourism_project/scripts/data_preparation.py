import os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from huggingface_hub import HfApi, login
from datasets import load_dataset

HF_TOKEN     = os.environ["HF_TOKEN"]
HF_USERNAME  = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
DATASET_REPO = f"{HF_USERNAME}/wellness-tourism-dataset"

login(token=HF_TOKEN)
api = HfApi()

ds = load_dataset(DATASET_REPO, data_files="tourism.csv", split="train")
df = ds.to_pandas()

df.drop(columns=["Unnamed: 0", "CustomerID"], inplace=True, errors="ignore")
df["Gender"]        = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")
df.drop_duplicates(inplace=True)
for col in df.select_dtypes(include="number").columns:
    df[col].fillna(df[col].median(), inplace=True)
for col in df.select_dtypes(include="object").columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

df["Designation"]    = df["Designation"].map({"Executive":1,"Manager":2,"Senior Manager":3,"AVP":4,"VP":5})
df["ProductPitched"] = df["ProductPitched"].map({"Basic":1,"Standard":2,"Deluxe":3,"Super Deluxe":4,"King":5})
le = LabelEncoder()
for col in ["TypeofContact","Occupation","Gender","MaritalStatus"]:
    df[col] = le.fit_transform(df[col])

X, y = df.drop("ProdTaken", axis=1), df["ProdTaken"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
train_df = X_tr.copy(); train_df["ProdTaken"] = y_tr.values
test_df  = X_te.copy(); test_df["ProdTaken"]  = y_te.values

os.makedirs("tourism_project/data", exist_ok=True)
train_df.to_csv("tourism_project/data/train.csv", index=False)
test_df.to_csv("tourism_project/data/test.csv",   index=False)

for fname in ["train.csv", "test.csv"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/data/{fname}",
        path_in_repo=fname, repo_id=DATASET_REPO, repo_type="dataset"
    )
print("Data preparation complete. Splits uploaded.")
