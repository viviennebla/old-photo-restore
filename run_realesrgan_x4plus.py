import argparse
from pathlib import Path

import cv2
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "work" / "models" / "RealESRGAN_x4plus.pth"


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def image_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    height, width = img.shape[:2]
    return width, height


def run(input_path: Path, output_path: Path, outscale: float, device_name: str, tile: int) -> None:
    device = pick_device(device_name)
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(MODEL_PATH),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=False,
        device=device,
    )

    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    output, _ = upsampler.enhance(img, outscale=outscale)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), output)
    width, height = image_size(output_path)
    print(f"realesrgan_model=RealESRGAN_x4plus")
    print(f"torch={torch.__version__} device={device}")
    print(f"outscale={outscale}")
    print(f"saved={output_path}")
    print(f"output_size={width}x{height}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outscale", type=float, default=1.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()
    run(args.input, args.output, args.outscale, args.device, args.tile)


if __name__ == "__main__":
    main()
