import argparse
from pathlib import Path

import cv2
import torch
from gfpgan import GFPGANer


MODEL_URLS = {
    "1.4": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
    "1.3": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
}


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def run(
    input_path: Path,
    output_path: Path,
    model_version: str,
    device_name: str,
    weight: float,
    only_center_face: bool,
    upscale: int,
) -> None:
    device = pick_device(device_name)
    print(f"torch={torch.__version__} device={device}")
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    restorer = GFPGANer(
        model_path=MODEL_URLS[model_version],
        upscale=upscale,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    cropped_faces, restored_faces, restored_img = restorer.enhance(
        img,
        has_aligned=False,
        only_center_face=only_center_face,
        paste_back=True,
        weight=weight,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), restored_img)
    print(f"detected_faces={len(cropped_faces)} restored_faces={len(restored_faces)}")
    print(f"saved={output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-version", choices=MODEL_URLS.keys(), default="1.4")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--only-center-face", action="store_true")
    parser.add_argument("--upscale", type=int, choices=[1, 2, 4], default=1)
    args = parser.parse_args()
    run(
        args.input,
        args.output,
        args.model_version,
        args.device,
        args.weight,
        args.only_center_face,
        args.upscale,
    )


if __name__ == "__main__":
    main()
