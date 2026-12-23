"""Make sure the raw file is in place and is the exact file this project was built on."""

import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from creditreplay.config import ROOT, load_config
from creditreplay.results import record

TOKEN_HELP = """
No Kaggle API token found. To create one:
  1. Sign in at https://www.kaggle.com and open Settings > API.
  2. Create a token and follow the instructions Kaggle shows for saving it.
     It belongs in your home folder (~/.kaggle/), never in this repo.
  3. Run `make data` again.
Or put accepted_2007_to_2018Q4.csv.gz in data/raw/ yourself.
"""


def has_token() -> bool:
    folder = Path.home() / ".kaggle"
    in_files = any((folder / name).exists() for name in ("kaggle.json", "access_token"))
    in_env = "KAGGLE_API_TOKEN" in os.environ or "KAGGLE_KEY" in os.environ
    return in_files or in_env


def download(dataset: str, target: Path) -> None:
    if not has_token():
        sys.exit(TOKEN_HELP)
    command = ["kaggle", "datasets", "download", "-d", dataset, "-f", target.name]
    subprocess.run([*command, "-p", str(target.parent)], check=True)
    zipped = target.with_name(target.name + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as archive:
            archive.extract(target.name, target.parent)
        zipped.unlink()


def main() -> None:
    config = load_config()["data"]
    target = ROOT / config["raw_file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print("Downloading about 374 MB from Kaggle...")
        download(config["kaggle_dataset"], target)
    with target.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != config["sha256"]:
        sys.exit(f"Checksum mismatch for {target.name}: got {digest}")
    record("raw_file", {"name": target.name, "bytes": target.stat().st_size, "sha256": digest})
    print(f"OK: {target.name} matches the expected checksum")


if __name__ == "__main__":
    main()
