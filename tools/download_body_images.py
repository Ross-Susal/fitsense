from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
path = snapshot_download(
    repo_id="UniqueData/body-measurements-dataset",
    repo_type="dataset",
    local_dir=str(ROOT / "data" / "body_measurements_dataset")
)

print("Dataset downloaded to:", path)
