import os
from huggingface_hub import HfApi, login

HF_TOKEN    = os.environ.get("HF_TOKEN",    "YOUR_HF_TOKEN")
HF_USERNAME = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
SPACE_REPO  = f"{HF_USERNAME}/wellness-tourism-streamlit"

login(token=HF_TOKEN)
api = HfApi()

api.create_repo(
    repo_id=SPACE_REPO, repo_type="space",
    space_sdk="streamlit", exist_ok=True
)
print(f"Space: https://huggingface.co/spaces/{SPACE_REPO}")

DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
for fname in ["app.py", "Dockerfile", "requirements.txt"]:
    fpath = os.path.join(DEPLOY_DIR, fname)
    if os.path.exists(fpath):
        api.upload_file(
            path_or_fileobj=fpath, path_in_repo=fname,
            repo_id=SPACE_REPO, repo_type="space"
        )
        print(f"  Uploaded: {fname}")
print("\nDeployment complete!")
