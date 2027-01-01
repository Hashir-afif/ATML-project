"""Extract once, then use the same frozen PACS cache on every shard."""
import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tgp.ablation import CACHE, DINO, REVISION, image_hash


@torch.inference_mode()
def main():
    from transformers import AutoImageProcessor, AutoModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    path = ROOT / CACHE
    if path.exists():
        raise FileExistsError(path)
    data = torch.load(ROOT / "data/pacs_images.pt", map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DINO, revision=REVISION)
    model = AutoModel.from_pretrained(DINO, revision=REVISION, use_safetensors=True).eval().to(device)
    mean, std = [torch.tensor(v, device=device).view(1, 3, 1, 1)
                 for v in (processor.image_mean, processor.image_std)]
    rows = []
    for batch in tqdm(data["images"].split(args.batch)):
        x = F.interpolate(batch.to(device).float() / 255, size=(224, 224),
                          mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        cls = model(pixel_values=(x - mean) / std).last_hidden_state[:, 0]
        rows.append(F.normalize(cls, dim=1).cpu())
    with path.open("xb") as stream:
        torch.save(dict(features=torch.cat(rows), labels=data["labels"], domains=data["domains"],
                        model=DINO, revision=REVISION, images_sha256=image_hash(data["images"])), stream)
    print("Saved", path)


if __name__ == "__main__":
    main()
