import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from basicsr.utils import img2tensor, tensor2img
from basicsr.archs.rrdbnet_arch import RRDBNet
from facexlib.utils.face_restoration_helper import get_center_face
from gfpgan import GFPGANer
from realesrgan import RealESRGANer
from torchvision.transforms.functional import normalize

from run_gfpgan_sample import MODEL_URLS, pick_device
from run_realesrgan_x4plus import MODEL_PATH


ROOT = Path(__file__).resolve().parent


def image_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    height, width = img.shape[:2]
    return width, height


def resize_image(input_path: Path, output_path: Path, width: int, height: int) -> None:
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")
    resized = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), resized)
    print(f"resized={width}x{height}")


@dataclass
class RestoreStats:
    detected_faces: int = 0
    restored_faces: int = 0
    scratch_mask_pixels: int = 0


class PrecomputedBgUpsampler:
    def __init__(self, bg_path: Path | None = None):
        self.bg_path = bg_path
        self.bg_img = None

    def set_image(self, bg_img) -> None:
        self.bg_img = bg_img

    def enhance(self, img, outscale=1):
        if self.bg_img is not None:
            return self.bg_img, None
        if self.bg_path is None:
            raise FileNotFoundError("No precomputed background is available")
        bg_img = cv2.imread(str(self.bg_path), cv2.IMREAD_COLOR)
        if bg_img is None:
            raise FileNotFoundError(f"Could not read precomputed background: {self.bg_path}")
        return bg_img, None


class LamaOnnxInpainter:
    """Small ONNX Runtime adapter for common two-input and four-channel LaMa exports."""

    def __init__(self, model_path: Path):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "LaMa requires ONNX Runtime. Install it with: "
                "./work/envs/face-py310/bin/python -m pip install onnxruntime"
            ) from error

        self.model_path = model_path
        # This 512px export is split into hundreds of tiny Core ML partitions on macOS.
        # CPU execution is substantially faster and avoids Core ML context warnings.
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.inputs = self.session.get_inputs()
        self.output_name = self.session.get_outputs()[0].name
        self.input_height, self.input_width = self._model_image_size()
        print(
            f"lama_model={model_path} provider={self.session.get_providers()[0]} "
            f"input_size={self.input_width}x{self.input_height}",
            flush=True,
        )

    @staticmethod
    def _fixed_dimension(value, fallback: int = 512) -> int:
        return value if isinstance(value, int) and value > 0 else fallback

    def _model_image_size(self) -> tuple[int, int]:
        image_input = next(
            (
                item
                for item in self.inputs
                if "image" in item.name.lower()
                or (len(item.shape) == 4 and item.shape[1] in (3, 4))
            ),
            self.inputs[0],
        )
        if len(image_input.shape) != 4:
            raise RuntimeError(f"Unsupported LaMa input shape: {image_input.shape}")
        return (
            self._fixed_dimension(image_input.shape[2]),
            self._fixed_dimension(image_input.shape[3]),
        )

    def _build_feed(self, image_tensor, mask_tensor) -> dict[str, object]:
        if len(self.inputs) == 1:
            model_input = self.inputs[0]
            channels = model_input.shape[1] if len(model_input.shape) == 4 else None
            if channels not in (4, "4", None):
                raise RuntimeError(
                    f"Unsupported one-input LaMa model shape: {model_input.shape}; expected four channels"
                )
            return {model_input.name: np.concatenate((image_tensor, mask_tensor), axis=1)}

        feed = {}
        for model_input in self.inputs:
            name = model_input.name.lower()
            channels = model_input.shape[1] if len(model_input.shape) == 4 else None
            if "mask" in name or channels in (1, "1"):
                feed[model_input.name] = mask_tensor
            elif "image" in name or channels in (3, "3"):
                feed[model_input.name] = image_tensor
        if len(feed) != len(self.inputs):
            shapes = {item.name: item.shape for item in self.inputs}
            raise RuntimeError(f"Unsupported LaMa ONNX inputs: {shapes}")
        return feed

    def _run_patch(self, patch, patch_mask):
        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        resized_image = cv2.resize(
            rgb,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_AREA,
        )
        resized_mask = cv2.resize(
            patch_mask,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_NEAREST,
        )
        image_tensor = resized_image.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        mask_tensor = (resized_mask.astype(np.float32)[None, None] > 127).astype(np.float32)
        output = np.asarray(self.session.run([self.output_name], self._build_feed(image_tensor, mask_tensor))[0])
        if output.ndim != 4:
            raise RuntimeError(f"Unsupported LaMa output shape: {output.shape}")
        if output.shape[1] == 3:
            output = output[0].transpose(1, 2, 0)
        elif output.shape[-1] == 3:
            output = output[0]
        else:
            raise RuntimeError(f"Unsupported LaMa output shape: {output.shape}")

        output_min = float(output.min())
        output_max = float(output.max())
        if output_min < -0.01:
            output = (output + 1.0) * 127.5
        elif output_max <= 1.5:
            output = output * 255.0
        output = np.clip(output, 0, 255).astype(np.uint8)
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return cv2.resize(output, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _expanded_box(x: int, y: int, width: int, height: int, image_width: int, image_height: int):
        context = max(48, int(max(width, height) * 0.9))
        left = max(0, x - context)
        top = max(0, y - context)
        right = min(image_width, x + width + context)
        bottom = min(image_height, y + height + context)

        target_side = max(right - left, bottom - top)
        center_x = (left + right) // 2
        center_y = (top + bottom) // 2
        left = max(0, center_x - target_side // 2)
        top = max(0, center_y - target_side // 2)
        right = min(image_width, left + target_side)
        bottom = min(image_height, top + target_side)
        left = max(0, right - target_side)
        top = max(0, bottom - target_side)
        return left, top, right, bottom

    def inpaint(self, image, mask):
        height, width = mask.shape[:2]
        group_kernel_size = max(9, min(41, int(min(height, width) * 0.012)))
        if group_kernel_size % 2 == 0:
            group_kernel_size += 1
        group_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (group_kernel_size, group_kernel_size),
        )
        grouped_mask = cv2.dilate(mask, group_kernel, iterations=1)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(grouped_mask, connectivity=8)
        regions = []
        for label in range(1, component_count):
            x, y, component_width, component_height, area = stats[label]
            if area < 16:
                continue
            regions.append((area, x, y, component_width, component_height))

        # Very fragmented damage is more coherent when inferred with the full-image context once.
        if len(regions) > 24:
            regions = [(height * width, 0, 0, width, height)]
        regions.sort(reverse=True)
        print(f"lama_regions={len(regions)}", flush=True)

        restored = image.copy()
        for _, x, y, component_width, component_height in regions:
            left, top, right, bottom = self._expanded_box(
                x,
                y,
                component_width,
                component_height,
                width,
                height,
            )
            patch_mask = mask[top:bottom, left:right]
            if not np.any(patch_mask):
                continue
            patch = restored[top:bottom, left:right]
            generated = self._run_patch(patch, patch_mask)
            alpha = cv2.GaussianBlur(patch_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=1.25)
            alpha = np.clip(alpha[..., None], 0.0, 1.0)
            restored[top:bottom, left:right] = np.clip(
                generated.astype(np.float32) * alpha + patch.astype(np.float32) * (1.0 - alpha),
                0,
                255,
            ).astype(np.uint8)
        return restored


def target_scale_for_mode(restore_mode: str) -> int:
    if restore_mode.endswith("_2x"):
        return 2
    if restore_mode.endswith("_4x"):
        return 4
    return 1


class RestorePipeline:
    def __init__(
        self,
        restore_mode: str,
        model_version: str,
        device_name: str,
        weight: float,
        only_center_face: bool,
        tile: int = 256,
        scratch_inpaint: bool = False,
        inpaint_backend: str = "none",
        damage_mask: str = "balanced",
        lama_model: Path | None = None,
    ):
        self.restore_mode = restore_mode
        self.model_version = model_version
        self.device = pick_device(device_name)
        self.device_name = device_name
        self.weight = weight
        self.only_center_face = only_center_face
        self.target_scale = target_scale_for_mode(restore_mode)
        self.tile = tile
        self.inpaint_backend = "opencv" if scratch_inpaint and inpaint_backend == "none" else inpaint_backend
        self.damage_mask = damage_mask
        default_lama_model = ROOT / "work" / "models" / "lama_fp32.onnx"
        legacy_lama_model = ROOT / "work" / "models" / "lama.onnx"
        self.lama_model = lama_model or (legacy_lama_model if legacy_lama_model.exists() else default_lama_model)
        self.lama_inpainter = None
        self.sr_upsampler = None
        self.face_restorer = None
        self.face_bg_upsampler = PrecomputedBgUpsampler()
        self.face_bg_restorer = None
        self.reported_device = False

    def report_device(self) -> None:
        if self.reported_device:
            return
        print(f"torch={torch.__version__} device={self.device}", flush=True)
        self.reported_device = True

    def get_sr_upsampler(self):
        if self.sr_upsampler is None:
            print("loading_full_image_sr_model=RealESRGAN_x4plus", flush=True)
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4,
            )
            self.sr_upsampler = RealESRGANer(
                scale=4,
                model_path=str(MODEL_PATH),
                model=model,
                tile=self.tile,
                tile_pad=10,
                pre_pad=0,
                half=False,
                device=self.device,
            )
        return self.sr_upsampler

    def get_face_restorer(self):
        if self.face_restorer is None:
            print(f"loading_face_model=GFPGANv{self.model_version}", flush=True)
            self.face_restorer = GFPGANer(
                model_path=MODEL_URLS[self.model_version],
                upscale=self.target_scale,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device=self.device,
            )
        return self.face_restorer

    def get_face_bg_restorer(self):
        if self.face_bg_restorer is None:
            print(f"loading_face_model=GFPGANv{self.model_version}", flush=True)
            self.face_bg_restorer = GFPGANer(
                model_path=MODEL_URLS[self.model_version],
                upscale=self.target_scale,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=self.face_bg_upsampler,
                device=self.device,
            )
        return self.face_bg_restorer

    def enhance_sr(self, img):
        self.report_device()
        output, _ = self.get_sr_upsampler().enhance(img, outscale=float(self.target_scale))
        return output

    def build_damage_mask(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        saturation = hsv[:, :, 1]
        if self.damage_mask == "conservative":
            bright_threshold = 232
            saturation_threshold = 55
            max_area_ratio = 0.035
            dilate_iterations = 1
        elif self.damage_mask == "aggressive":
            bright_threshold = 202
            saturation_threshold = 95
            max_area_ratio = 0.18
            dilate_iterations = 3
        else:
            bright_threshold = 218
            saturation_threshold = 75
            max_area_ratio = 0.09
            dilate_iterations = 2

        bright_low_sat = ((gray > bright_threshold) & (saturation < saturation_threshold)).astype("uint8") * 255

        top_hat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, top_hat_kernel)
        _, thin_bright = cv2.threshold(top_hat, 24, 255, cv2.THRESH_BINARY)
        candidate = cv2.bitwise_or(bright_low_sat, thin_bright)

        height, width = gray.shape[:2]
        margin_x = int(width * 0.03)
        margin_y = int(height * 0.03)
        safe_area = np.zeros_like(candidate)
        safe_area[margin_y : height - margin_y, margin_x : width - margin_x] = 255
        candidate = cv2.bitwise_and(candidate, safe_area)

        components, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
        mask = np.zeros_like(candidate)
        max_area = int(width * height * max_area_ratio)
        for label in range(1, components):
            x, y, component_width, component_height, area = stats[label]
            if area < 8 or area > max_area:
                continue
            if x <= margin_x or y <= margin_y or x + component_width >= width - margin_x:
                continue
            mask[labels == label] = 255

        if int(np.count_nonzero(mask)) > 0:
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)
        return mask

    def inpaint_scratch_damage(self, img):
        mask = self.build_damage_mask(img)
        mask_pixels = int(np.count_nonzero(mask))
        if mask_pixels == 0:
            return img, 0
        if self.inpaint_backend == "opencv":
            restored = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
            return restored, mask_pixels
        if self.inpaint_backend == "lama_onnx":
            if not self.lama_model.exists():
                raise FileNotFoundError(
                    f"LaMa ONNX model not found: {self.lama_model}. "
                    "Download lama_fp32.onnx there, choose another model path, or use OpenCV inpaint."
                )
            if self.lama_inpainter is None:
                self.lama_inpainter = LamaOnnxInpainter(self.lama_model)
            return self.lama_inpainter.inpaint(img, mask), mask_pixels
        return img, 0

    def enhance_detection_image(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def set_helper_faces_from_bboxes(self, helper, bboxes, eye_dist_threshold: int = 5) -> int:
        helper.all_landmarks_5 = []
        helper.det_faces = []
        height, width = helper.input_img.shape[:2]

        for bbox in bboxes:
            eye_dist = np.linalg.norm([bbox[5] - bbox[7], bbox[6] - bbox[8]])
            if eye_dist < eye_dist_threshold:
                continue
            if helper.template_3points:
                landmark = np.array([[bbox[i], bbox[i + 1]] for i in range(5, 11, 2)])
            else:
                landmark = np.array([[bbox[i], bbox[i + 1]] for i in range(5, 15, 2)])
            helper.all_landmarks_5.append(landmark)
            helper.det_faces.append(bbox[0:5])

        if not helper.det_faces:
            return 0
        if self.only_center_face:
            helper.det_faces, center_idx = get_center_face(helper.det_faces, height, width)
            helper.all_landmarks_5 = [helper.all_landmarks_5[center_idx]]
        return len(helper.det_faces)

    def detect_faces_with_fallback(self, helper, img) -> int:
        helper.read_image(img)
        detected = helper.get_face_landmarks_5(only_center_face=self.only_center_face, eye_dist_threshold=5)
        if detected:
            return detected

        print("face_detection_fallback=scaled_default_threshold resize=768", flush=True)
        helper.clean_all()
        helper.read_image(img)
        detected = helper.get_face_landmarks_5(
            only_center_face=self.only_center_face,
            resize=768,
            eye_dist_threshold=5,
        )
        if detected:
            return detected

        enhanced = self.enhance_detection_image(img)
        height, width = enhanced.shape[:2]
        for resize in (768, 1024, None):
            scale = 1.0
            detect_img = enhanced
            resize_label = "original"
            if resize is not None:
                scale = min(height, width) / resize
                resized_width = int(width / scale)
                resized_height = int(height / scale)
                detect_img = cv2.resize(enhanced, (resized_width, resized_height), interpolation=cv2.INTER_LANCZOS4)
                resize_label = str(resize)

            for threshold in (0.8, 0.6, 0.4):
                helper.clean_all()
                helper.read_image(img)
                with torch.no_grad():
                    bboxes = helper.face_det.detect_faces(detect_img, threshold) * scale
                detected = self.set_helper_faces_from_bboxes(helper, bboxes)
                if detected:
                    print(
                        f"face_detection_fallback=clahe_low_threshold resize={resize_label} threshold={threshold}",
                        flush=True,
                    )
                    return detected
        return 0

    def enhance_faces(self, img, restorer: GFPGANer) -> tuple[object, RestoreStats]:
        helper = restorer.face_helper
        helper.clean_all()
        self.detect_faces_with_fallback(helper, img)
        helper.align_warp_face()

        for cropped_face in helper.cropped_faces:
            cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_face_t = cropped_face_t.unsqueeze(0).to(restorer.device)
            try:
                output = restorer.gfpgan(cropped_face_t, return_rgb=False, weight=self.weight)[0]
                restored_face = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
            except RuntimeError as error:
                print(f"\tFailed inference for GFPGAN: {error}.", flush=True)
                restored_face = cropped_face
            helper.add_restored_face(restored_face.astype("uint8"))

        if restorer.bg_upsampler is not None:
            bg_img = restorer.bg_upsampler.enhance(img, outscale=restorer.upscale)[0]
        else:
            bg_img = None
        helper.get_inverse_affine(None)
        restored_img = helper.paste_faces_to_input_image(upsample_img=bg_img)
        stats = RestoreStats(detected_faces=len(helper.cropped_faces), restored_faces=len(helper.restored_faces))
        return restored_img, stats

    def process_image(self, input_path: Path, output_path: Path) -> RestoreStats:
        img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        scratch_mask_pixels = 0
        if self.inpaint_backend != "none":
            img, scratch_mask_pixels = self.inpaint_scratch_damage(img)
            print(
                f"inpaint_backend={self.inpaint_backend} damage_mask={self.damage_mask} "
                f"mask_pixels={scratch_mask_pixels}",
                flush=True,
            )

        if self.restore_mode == "face":
            print("pipeline=face_only", flush=True)
            self.report_device()
            output_img, stats = self.enhance_faces(img, self.get_face_restorer())
        elif self.restore_mode.startswith("sr_face"):
            print(f"pipeline={self.restore_mode}", flush=True)
            print("full_image_sr_model=RealESRGAN_x4plus", flush=True)
            sr_img = self.enhance_sr(img)
            print("face_fusion=parallel_original_face_to_sr_background", flush=True)
            self.face_bg_upsampler.set_image(sr_img)
            output_img, stats = self.enhance_faces(img, self.get_face_bg_restorer())
            print("face_source=original_image", flush=True)
            print("face_background=in_memory_sr_frame", flush=True)
        else:
            print(f"pipeline={self.restore_mode}", flush=True)
            print("full_image_sr_model=RealESRGAN_x4plus", flush=True)
            output_img = self.enhance_sr(img)
            stats = RestoreStats()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), output_img)
        width, height = image_size(output_path)
        stats.scratch_mask_pixels = scratch_mask_pixels
        print(f"detected_faces={stats.detected_faces} restored_faces={stats.restored_faces}", flush=True)
        print(f"saved={output_path}", flush=True)
        print(f"output_size={width}x{height}", flush=True)
        return stats


def run_sr(input_path: Path, output_path: Path, target_scale: int, device: str) -> None:
    print("full_image_sr_model=RealESRGAN_x4plus")
    pipeline = RestorePipeline(f"sr_{target_scale}x" if target_scale > 1 else "sr_keep", "1.4", device, 0.35, False)
    pipeline.process_image(input_path, output_path)


def run_gfpgan_with_background(
    input_path: Path,
    background_path: Path,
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
        bg_upsampler=PrecomputedBgUpsampler(background_path),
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
    print("face_source=original_image")
    print(f"face_background={background_path}")
    print(f"detected_faces={len(cropped_faces)} restored_faces={len(restored_faces)}")
    print(f"saved={output_path}")


def run_pipeline(
    input_path: Path,
    output_path: Path,
    restore_mode: str,
    model_version: str,
    device: str,
    weight: float,
    only_center_face: bool,
    scratch_inpaint: bool = False,
    inpaint_backend: str = "none",
    damage_mask: str = "balanced",
    lama_model: Path | None = None,
) -> RestoreStats:
    pipeline = RestorePipeline(
        restore_mode,
        model_version,
        device,
        weight,
        only_center_face,
        scratch_inpaint=scratch_inpaint,
        inpaint_backend=inpaint_backend,
        damage_mask=damage_mask,
        lama_model=lama_model,
    )
    return pipeline.process_image(input_path, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--restore-mode",
        choices=[
            "face",
            "sr_keep",
            "sr_2x",
            "sr_4x",
            "sr_face_keep",
            "sr_face_2x",
            "sr_face_4x",
        ],
        default="sr_face_keep",
    )
    parser.add_argument("--model-version", choices=["1.4", "1.3"], default="1.4")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--weight", type=float, default=0.35)
    parser.add_argument("--only-center-face", action="store_true")
    parser.add_argument("--scratch-inpaint", action="store_true")
    parser.add_argument("--inpaint-backend", choices=["none", "opencv", "lama_onnx"], default="none")
    parser.add_argument("--damage-mask", choices=["conservative", "balanced", "aggressive"], default="balanced")
    parser.add_argument("--lama-model", type=Path)
    args = parser.parse_args()

    run_pipeline(
        args.input,
        args.output,
        args.restore_mode,
        args.model_version,
        args.device,
        args.weight,
        args.only_center_face,
        args.scratch_inpaint,
        args.inpaint_backend,
        args.damage_mask,
        args.lama_model,
    )


if __name__ == "__main__":
    main()
