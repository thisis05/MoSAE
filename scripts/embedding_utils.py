from pathlib import Path

import torch
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def device_from(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_clip(model_name, device):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    return model, CLIPProcessor.from_pretrained(model_name)


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def embed_texts(texts, model, processor, device, batch_size):
    outputs = []
    for batch in tqdm(batches(texts, batch_size), total=(len(texts) + batch_size - 1) // batch_size, desc="text", unit="batch"):
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
        with torch.inference_mode():
            outputs.append(model.get_text_features(**{name: value.to(device) for name, value in inputs.items()}).cpu())
    return torch.cat(outputs) if outputs else torch.empty((0, model.config.projection_dim))


def embed_images(paths, model, processor, device, batch_size):
    outputs, missing = [], 0
    for batch in tqdm(batches(paths, batch_size), total=(len(paths) + batch_size - 1) // batch_size, desc="image", unit="batch"):
        features = torch.zeros((len(batch), model.config.projection_dim))
        images, positions = [], []
        for position, path in enumerate(batch):
            if path is None:
                missing += 1
                continue
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
                positions.append(position)
            except OSError:
                missing += 1
        if images:
            inputs = processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                values = model.get_image_features(**{name: value.to(device) for name, value in inputs.items()}).cpu()
            features[positions] = values
        outputs.append(features)
    return (torch.cat(outputs) if outputs else torch.empty((0, model.config.projection_dim))), missing


def image_index(directory):
    if directory is None or not directory.exists():
        return {}
    return {path.stem: path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}


def find_image_directory(root, name=None):
    candidates = [root] + [path for path in root.rglob("*") if path.is_dir()]
    candidates = [path for path in candidates if "image" in path.name.lower() and (name is None or name.lower() in path.name.lower())]
    return next((path for path in candidates if image_index(path)), None)


def item_key(value):
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def output_paths(directory, text_name, image_name):
    directory.mkdir(parents=True, exist_ok=True)
    return directory / text_name, directory / image_name
