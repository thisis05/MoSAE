import argparse
import html
import json
from pathlib import Path

import torch

from embedding_utils import device_from, embed_images, embed_texts, find_image_directory, image_index, load_clip, output_paths


def parse_args():
    parser = argparse.ArgumentParser(description="Create CLIP embeddings from MM-Graph raw text and images.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text-output", default="clip_text_feat.pt")
    parser.add_argument("--image-output", default="clip_image_feat.pt")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def plain_text(value):
    if isinstance(value, dict):
        return " ".join(plain_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(plain_text(item) for item in value)
    return "" if value is None else html.unescape(str(value)).strip()


def raw_texts(path):
    with path.open(encoding="utf-8") as handle:
        return {str(item["asin"]): plain_text(item.get("raw_text")) for line in handle if line.strip() for item in [json.loads(line)] if "asin" in item}


def run_dataset(directory, raw_directory, model, processor, device, args):
    name = directory.name
    mapping = {str(key): int(value) for key, value in torch.load(directory / "node_mapping.pt", map_location="cpu").items()}
    size = max(mapping.values()) + 1
    # Embedding rows are placed at their corresponding graph node IDs.
    asins = [""] * size
    for asin, node_id in mapping.items():
        asins[node_id] = asin
    text_path, image_path = output_paths(directory, args.text_output, args.image_output)
    requested = [path for path, enabled in ((text_path, not args.image_only), (image_path, not args.text_only)) if enabled]
    if not args.force and all(path.exists() for path in requested):
        print(f"[{name}] outputs already exist")
        return
    print(f"[{name}] nodes={size}")
    if not args.image_only:
        texts = raw_texts(raw_directory / f"{name}-raw-text.jsonl")
        torch.save(embed_texts([texts.get(asin, "") for asin in asins], model, processor, device, args.batch_size), text_path)
    if not args.text_only:
        images = image_index(find_image_directory(raw_directory, name))
        embeddings, missing = embed_images([images.get(asin) for asin in asins], model, processor, device, args.batch_size)
        torch.save(embeddings, image_path)
        print(f"[{name}] missing_images={missing}")


def main():
    args = parse_args()
    if args.text_only and args.image_only:
        raise SystemExit("Choose at most one of --text-only and --image-only.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    raw_directory = args.data_root / "raw-data"
    directories = [args.data_root / name for name in args.datasets] if args.datasets else [path for path in args.data_root.iterdir() if path.is_dir() and (path / "node_mapping.pt").exists()]
    if not directories:
        raise SystemExit("No MM-Graph datasets found.")
    device = device_from(args.device)
    model, processor = load_clip(args.model_name, device)
    for directory in directories:
        run_dataset(directory, raw_directory, model, processor, device, args)


if __name__ == "__main__":
    main()
