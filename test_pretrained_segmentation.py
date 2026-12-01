"""Run a standalone pretrained semantic-segmentation experiment on one image.

This script does not connect to the ESP32-CAM and does not import the live
application. The model is trained on ADE20K scene classes; its predictions
must be evaluated on the project's side-mounted camera images before use.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
RELEVANT_LABELS = {
    "road",
    "floor",
    "sidewalk",
    "earth",
    "field",
    "sand",
    "land",
    "dirt track",
}
GROUND_LABELS = {"road", "sidewalk", "earth", "field", "sand", "land", "dirt track"}
PALETTE = np.array(
    [
        (0, 0, 0),
        (64, 128, 255),
        (80, 200, 80),
        (210, 170, 80),
        (220, 80, 80),
        (180, 80, 220),
        (40, 180, 220),
    ],
    dtype=np.uint8,
)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but this PyTorch build cannot use MPS.")
        return torch.device("mps")
    if requested == "auto" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_labels(model: SegformerForSemanticSegmentation) -> None:
    labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
    print(f"Model: {MODEL_ID}")
    print(f"Available classes ({len(labels)}):")
    print(", ".join(f"{index}: {label}" for index, label in enumerate(labels)))
    relevant = [
        f"{index}: {label}"
        for index, label in enumerate(labels)
        if label.strip().lower() in RELEVANT_LABELS
    ]
    print("Relevant ADE20K classes: " + ", ".join(relevant))
    print(
        "Interpretation: ADE20K includes road and several surface-related "
        "classes, but 'road' is not a universal ground class and does not "
        "automatically include indoor floors or every ground material."
    )


def make_palette_mask(class_ids: np.ndarray) -> Image.Image:
    colors = PALETTE[class_ids % len(PALETTE)]
    return Image.fromarray(colors, mode="RGB")


def add_legend(
    image: Image.Image, class_ids: np.ndarray, labels: dict[int, str]
) -> Image.Image:
    present = sorted(int(value) for value in np.unique(class_ids))
    legend = Image.new("RGB", (image.width, 34 + 22 * len(present)), "white")
    draw = ImageDraw.Draw(legend)
    draw.text((8, 8), "Predicted classes", fill="black")
    for row, class_id in enumerate(present):
        color = tuple(int(value) for value in PALETTE[class_id % len(PALETTE)])
        y = 32 + row * 22
        draw.rectangle((8, y, 24, y + 16), fill=color)
        draw.text((30, y), f"{class_id}: {labels[class_id]}", fill="black")
    return legend


def run(image_path: Path, output_path: Path, device_name: str) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")

    device = choose_device(device_name)
    print(f"Device: {device}")
    image = Image.open(image_path).convert("RGB")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    print_labels(model)

    inputs = processor(images=image, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(
        logits, size=(image.height, image.width), mode="bilinear", align_corners=False
    )
    class_ids = logits.argmax(dim=1)[0].detach().to("cpu").numpy().astype(np.int64)

    mask = make_palette_mask(class_ids)
    overlay = Image.blend(image, mask, alpha=0.45)
    legend = add_legend(mask, class_ids, model.config.id2label)

    canvas = Image.new("RGB", (image.width * 3, image.height + legend.height), "white")
    canvas.paste(image, (0, 0))
    canvas.paste(mask, (image.width, 0))
    canvas.paste(overlay, (image.width * 2, 0))
    canvas.paste(legend, (0, image.height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Saved visualization: {output_path}")
    print("Panel order: original | predicted class mask | blended overlay.")
    print(
        "This is an evaluation experiment only. It does not connect to the "
        "camera or alter blind_spot_overlay.py."
    )


def create_test_image(path: Path) -> None:
    """Create a local, synthetic smoke-test image without camera access."""
    image = Image.new("RGB", (640, 480), (105, 150, 205))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 230), (640, 210), (640, 480), (0, 480)], fill=(75, 78, 82))
    draw.rectangle((430, 255, 590, 390), fill=(190, 40, 35))
    draw.rectangle((475, 220, 555, 255), fill=(30, 30, 30))
    draw.line((0, 360, 640, 330), fill=(245, 245, 245), width=5)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"Created synthetic test image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="local image to segment")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/pretrained_segmentation.png")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument(
        "--create-test-image",
        type=Path,
        metavar="PATH",
        help="create a synthetic local image, then exit",
    )
    args = parser.parse_args()
    if args.create_test_image:
        create_test_image(args.create_test_image)
        return
    if args.image is None:
        parser.error("provide an image path or use --create-test-image PATH")
    run(args.image, args.output, args.device)


if __name__ == "__main__":
    main()
