"""Compute and cache the RefBank speaker task's embeddings (run once, before the task).

Reads a local RefBank export (``--data-dir``, default ``examples/refbank/task/data``)
and writes, in ``<data-dir>/embeddings/`` (``refbank_speaker_data.cache_path``; with
``--datasets``, the file names add the subset, so the full caches stay):

- ``utterances__<model>.npz``: one sentence embedding per speaker trial (all
  the describer's messages of the trial, joined in order; see
  ``refbank_speaker_data.speaker_trials``), from a sentence-transformers model
  (default ``sentence-transformers/all-mpnet-base-v2``, 768-D, unit length);
- with ``--clip``, ``images__<model>.npz``: one CLIP image embedding per
  image id shown in those trials that has a file (default
  ``openai/clip-vit-base-patch32``, 512-D, unit length). SVGs are rasterized
  with cairosvg, and transparency is composited onto white.

Images are found in ``--image-dir`` through ``--image-metadata``, a CSV with
``image_id`` and ``image_path`` (relative to the image folder; refbank-import's
``image_data/image_metadata.csv`` has this form), or else as a file in the
folder named after the image id (``.svg``, ``.png``, ``.jpg``, ``.jpeg``).
Images found neither way are listed and get no embedding.

It prints the number of speaker trials (per dataset) and the exact-repeat
rate: the share of speaker trials whose utterance repeats an earlier one for
the same target in the same game, whose embedding a model can copy.

Needs the ``refbank-embeddings`` extra and downloads public model weights on
first use; it reads no participant data from anywhere but ``--data-dir``:

    uv run --extra refbank-embeddings python examples/refbank/data_gen/embed_speaker.py [--clip --image-dir DIR]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import tyro
from pyprojroot import here

sys.path.append(str(here("examples/refbank/task")))
from refbank_speaker_data import (DEFAULT_CLIP_MODEL, DEFAULT_UTTERANCE_MODEL, cache_path,  # noqa: E402
                                  exact_repeat_rate, speaker_trials, write_cache)

IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg")


@dataclass
class Args:
    data_dir: Path = here("examples/refbank/task/data")
    """The folder holding your RefBank export (trials, selections, messages)."""
    utterance_model: str = DEFAULT_UTTERANCE_MODEL
    """A sentence-transformers model name."""
    datasets: tuple[str, ...] | None = None
    """Embed only these dataset_id values (default: every dataset)."""
    clip: bool = False
    """Also embed the images with a CLIP image encoder."""
    clip_model: str = DEFAULT_CLIP_MODEL
    """A Hugging Face CLIP model name."""
    image_dir: Path | None = None
    """The folder of image files (needed with --clip)."""
    image_metadata: Path | None = None
    """A CSV with image_id and image_path (relative to --image-dir)."""
    batch_size: int = 64
    device: str | None = None
    """A torch device, such as cuda or mps (default: the library's choice)."""


def sentence_encoder(model: str, batch_size: int = 64, device: str | None = None
                     ) -> Callable[[Sequence[str]], np.ndarray]:
    """Unit-length sentence embeddings from a sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, device=device)
    return lambda texts: encoder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=True)


def _open_image(path: Path):
    from PIL import Image

    if path.suffix.lower() == ".svg":
        import io

        import cairosvg

        image = Image.open(io.BytesIO(cairosvg.svg2png(url=str(path))))
    else:
        image = Image.open(path)
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, image).convert("RGB")


def clip_encoder(model: str, batch_size: int = 64, device: str | None = None
                 ) -> Callable[[Sequence[Path]], np.ndarray]:
    """Unit-length CLIP image embeddings (the vision tower's projected output)."""
    import os

    import torch
    from transformers import CLIPModel, CLIPProcessor

    # openai/clip-vit-* ship PyTorch weights only; transformers would otherwise start a thread that
    # fetches a converted safetensors copy, which can hang the process at exit.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

    clip = CLIPModel.from_pretrained(model).eval().to(device or "cpu")
    processor = CLIPProcessor.from_pretrained(model)

    def encode(paths: Sequence[Path]) -> np.ndarray:
        out = []
        for start in range(0, len(paths), batch_size):
            images = [_open_image(Path(p)) for p in paths[start:start + batch_size]]
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(clip.device)
            with torch.no_grad():
                features = clip.visual_projection(clip.vision_model(pixel_values=pixels).pooler_output)
            out.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, clip.config.projection_dim))

    return encode


def find_images(image_ids: Sequence[str], image_dir: Path, metadata: Path | None = None
                ) -> tuple[dict[str, Path], list[str]]:
    """Each image id's file, through ``metadata`` or by file name, and the ids with none.
    A missing folder or metadata file, or metadata without ``image_id`` and
    ``image_path`` columns, exits with a message naming them."""
    if not Path(image_dir).is_dir():
        raise SystemExit(f"--image-dir {image_dir} is not a folder")
    listed: dict[str, str] = {}
    if metadata is not None:
        if not Path(metadata).is_file():
            raise SystemExit(f"--image-metadata {metadata} does not exist")
        table = pd.read_csv(metadata, dtype=str, keep_default_na=False)
        absent = [c for c in ("image_id", "image_path") if c not in table.columns]
        if absent:
            raise SystemExit(f"--image-metadata {metadata} lacks column(s) {absent}; it has {list(table.columns)}")
        listed = {i: p for i, p in zip(table["image_id"], table["image_path"]) if p not in ("", "NA")}
    by_name = {p.stem: p for p in sorted(Path(image_dir).iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}
    found, missing = {}, []
    for image in image_ids:
        if image in listed and (Path(image_dir) / listed[image]).is_file():
            found[image] = Path(image_dir) / listed[image]
        elif image in by_name:
            found[image] = by_name[image]
        else:
            missing.append(image)
    return found, missing


def main(args: Args, encode_texts: Callable[[Sequence[str]], np.ndarray] | None = None,
         encode_images: Callable[[Sequence[Path]], np.ndarray] | None = None) -> None:
    """Embed and cache; the encoders default to the models named in ``args``."""
    if args.clip and args.image_dir is None:
        raise SystemExit("--clip needs --image-dir, the folder of image files (see examples/refbank/README.md)")
    trials = speaker_trials(args.data_dir, args.datasets)
    encode_texts = encode_texts or sentence_encoder(args.utterance_model, args.batch_size, args.device)
    embeddings = encode_texts(trials["utterance_text"].tolist())
    path = cache_path(args.data_dir, "utterances", args.utterance_model, args.datasets)
    write_cache(path, keys=trials["trial_id"].tolist(), embeddings=embeddings, model=args.utterance_model,
                texts=trials["utterance_text"].tolist())
    print(f"{len(trials)} speaker trials, {np.shape(embeddings)[1]}-D embeddings of {args.utterance_model} -> {path}")
    if "dataset_id" in trials.columns:
        for dataset, n in trials.groupby("dataset_id").size().items():
            print(f"  {dataset}: {n}")
    print(f"exact-repeat rate: {exact_repeat_rate(trials):.3f} (speaker trials that repeat an earlier utterance "
          f"for the same target in the game, word for word)")
    if not args.clip:
        return
    image_ids = sorted({i for s in trials["option_set"] for i in s} | set(trials["target"]))
    found, missing = find_images(image_ids, args.image_dir, args.image_metadata)
    encode_images = encode_images or clip_encoder(args.clip_model, args.batch_size, args.device)
    path = cache_path(args.data_dir, "images", args.clip_model, args.datasets)
    write_cache(path, keys=list(found), embeddings=encode_images(list(found.values())), model=args.clip_model)
    print(f"{len(found)} of {len(image_ids)} images embedded with {args.clip_model} -> {path}")
    if missing:
        print(f"no image file for {len(missing)}: {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")


if __name__ == "__main__":
    main(tyro.cli(Args))
