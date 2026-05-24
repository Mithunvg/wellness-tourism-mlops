import os
from huggingface_hub import HfApi, login

HF_TOKEN     = os.environ["HF_TOKEN"]
HF_USERNAME  = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
DATASET_REPO = f"{HF_USERNAME}/wellness-tourism-dataset"

login(token=HF_TOKEN)
api = HfApi()
api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True)
api.upload_file(
    path_or_fileobj="tourism_project/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=DATASET_REPO, repo_type="dataset"
)
print("Raw dataset registered on Hugging Face.")
