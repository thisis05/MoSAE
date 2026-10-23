import argparse
from pathlib import Path

import pandas as pd
import torch

from embedding_utils import device_from, embed_images, embed_texts, find_image_directory, image_index, item_key, load_clip, output_paths


def parse_args():
    parser = argparse.ArgumentParser(description="Create CLIP embeddings from MAGB raw text and images.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--text-column")
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text-output", default="clip_text_feat.pt")
    parser.add_argument("--image-output", default="clip_image_feat.pt")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def csv_file(directory):
    preferred = directory / f"{directory.name}.csv"
    return preferred if preferred.exists() else next(iter(sorted(directory.glob("*.csv"))), None)


def text_column(frame, requested):
    if requested:
        if requested not in frame:
            raise ValueError(f"Missing text column: {requested}")
        return requested
    return next((name for name in ("text", "caption", "description", "title") if name in frame), None)


def run_dataset(directory, model, processor, device, args):
    csv_path = csv_file(directory)
    if csv_path is None:
        raise FileNotFoundError(f"No CSV file found in {directory}")
    text_path, image_path = output_paths(directory, args.text_output, args.image_output)
    requested = [path for path, enabled in ((text_path, not args.image_only), (image_path, not args.text_only)) if enabled]
    if not args.force and all(path.exists() for path in requested):
        print(f"[{directory.name}] outputs already exist")
        return
    frame = pd.read_csv(csv_path)
    print(f"[{directory.name}] nodes={len(frame)}")
    if not args.image_only:
        column = text_column(frame, args.text_column)
        if column is None:
            raise ValueError(f"No text column found in {csv_path}")
        texts = ["" if pd.isna(value) else str(value) for value in frame[column]]
        torch.save(embed_texts(texts, model, processor, device, args.batch_size), text_path)
    if not args.text_only:
        images = image_index(find_image_directory(directory))
        paths = [images.get(item_key(row.get("id", index))) for index, (_, row) in enumerate(frame.iterrows())]
        embeddings, missing = embed_images(paths, model, processor, device, args.batch_size)
        torch.save(embeddings, image_path)
        print(f"[{directory.name}] missing_images={missing}")


def main():
    args = parse_args()
    if args.text_only and args.image_only:
        raise SystemExit("Choose at most one of --text-only and --image-only.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    directories = [args.data_root / name for name in args.datasets] if args.datasets else [path for path in args.data_root.iterdir() if path.is_dir() and csv_file(path)]
    if not directories:
        raise SystemExit("No MAGB datasets found.")
    device = device_from(args.device)
    model, processor = load_clip(args.model_name, device)
    for directory in directories:
        run_dataset(directory, model, processor, device, args)


if __name__ == "__main__":
    main()
