"""Download pinned GSM8K and Qwen3 checkpoints for the vLLM benchmark."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download


@dataclass(frozen=True)
class Asset:
    repo_id: str
    revision: str
    destination: str
    repo_type: str = "model"
    allow_patterns: str | None = None


ASSETS = {
    "gsm8k": Asset(
        repo_id="openai/gsm8k",
        revision="740312add88f781978c0658806c59bc2815b9866",
        destination="datasets/gsm8k",
        repo_type="dataset",
        allow_patterns="main/test-00000-of-00001.parquet",
    ),
    "target": Asset(
        repo_id="Qwen/Qwen3-8B",
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        destination="models/Qwen3-8B",
    ),
    "draft": Asset(
        repo_id="bingyang-lei/Qwen3-8B-Ins-Draft-OPD",
        revision="d38409dec1518aec367eaaaea3ddb38a39e94ae3",
        destination="models/Qwen3-8B-Ins-Draft-OPD",
    ),
}


def download(asset: Asset, output_dir: Path, dry_run: bool) -> None:
    destination = output_dir / asset.destination
    print(f"{asset.repo_id}@{asset.revision}")
    result = snapshot_download(
        repo_id=asset.repo_id,
        repo_type=asset.repo_type,
        revision=asset.revision,
        local_dir=destination,
        allow_patterns=asset.allow_patterns,
        dry_run=dry_run,
    )
    if isinstance(result, list):
        if not result:
            raise RuntimeError(f"No files matched in {asset.repo_id}")
        remaining = sum(file.file_size for file in result if file.will_download)
        print(
            f"  {len(result)} files, {remaining:,} bytes to download -> {destination}"
        )
    elif asset.allow_patterns is not None:
        print(f"  {Path(result) / asset.allow_patterns}")
    else:
        print(f"  {result}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "assets",
        help="Directory for benchmark assets (default: assets next to this script).",
    )
    parser.add_argument(
        "--only",
        choices=("all", *ASSETS),
        default="all",
        help="Select a single download (default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check file availability and size without downloading data or weights.",
    )
    args = parser.parse_args()
    assets = ASSETS.values() if args.only == "all" else (ASSETS[args.only],)
    for asset in assets:
        download(asset, args.output_dir.expanduser().resolve(), args.dry_run)


if __name__ == "__main__":
    main()
