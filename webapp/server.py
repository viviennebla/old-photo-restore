from __future__ import annotations

import cgi
import json
import mimetypes
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = ROOT / "work" / "webapp" / "uploads"
DEFAULT_RESULT_DIR = ROOT / "outputs" / "webapp"
SCRIPT = ROOT / "run_restore_pipeline.py"
VIDEO_SCRIPT = ROOT / "run_restore_video.py"
DEFAULT_LAMA_MODEL = ROOT / "work" / "models" / "lama_fp32.onnx"
PYTHON = ROOT / "work" / "envs" / "face-py310" / "bin" / "python"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024

jobs: dict[str, "Job"] = {}
jobs_lock = threading.Lock()
inference_lock = threading.Lock()


@dataclass
class Job:
    id: str
    input_path: Path
    output_path: Path
    params: dict[str, object]
    media_kind: str
    status: str = "queued"
    log: list[str] = field(default_factory=list)
    error: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    detected_faces: int | None = None
    restored_faces: int | None = None
    processed_frames: int | None = None
    total_frames: int | None = None

    def as_dict(self) -> dict[str, object]:
        elapsed = None
        if self.started_at:
            elapsed = round((self.ended_at or time.time()) - self.started_at, 2)
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "log": self.log[-80:],
            "params": self.params,
            "media_kind": self.media_kind,
            "elapsed": elapsed,
            "detected_faces": self.detected_faces,
            "restored_faces": self.restored_faces,
            "processed_frames": self.processed_frames,
            "total_frames": self.total_frames,
            "input_url": f"/files/uploads/{self.input_path.name}",
            "output_url": f"/files/jobs/{self.id}/output" if self.output_path.exists() else None,
            "output_path": str(self.output_path),
        }


def safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".mp4",
        ".mov",
        ".m4v",
        ".avi",
        ".mkv",
        ".webm",
        ".mpeg",
        ".mpg",
    }:
        return suffix
    return ".png"


def media_kind_from_suffix(suffix: str) -> str:
    if suffix in {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}:
        return "video"
    return "image"


def parse_bool(value: object) -> bool:
    return str(value).lower() in {"1", "true", "yes", "on"}


def resolve_output_dir(value: object) -> Path:
    raw = str(value).strip() if value is not None else ""
    path = Path(raw or "outputs/webapp").expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def resolve_model_path(value: object) -> Path:
    raw = str(value).strip() if value is not None else ""
    path = Path(raw or DEFAULT_LAMA_MODEL).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def parse_params(form: cgi.FieldStorage) -> dict[str, object]:
    def get(name: str, default: str) -> str:
        item = form[name] if name in form else None
        if item is None or item.value is None:
            return default
        return str(item.value)

    model_version = get("model_version", "1.4")
    if model_version not in {"1.4", "1.3"}:
        model_version = "1.4"

    device = get("device", "auto")
    if device not in {"auto", "mps", "cpu"}:
        device = "auto"

    try:
        weight = max(0.0, min(1.0, float(get("weight", "0.5"))))
    except ValueError:
        weight = 0.5

    restore_mode = get("restore_mode", "sr_face_keep")
    if restore_mode not in {
        "face",
        "sr_keep",
        "sr_2x",
        "sr_4x",
        "sr_face_keep",
        "sr_face_2x",
        "sr_face_4x",
    }:
        restore_mode = "sr_face_keep"

    timing_mode = get("timing_mode", "auto")
    if timing_mode not in {"auto", "cfr", "vfr"}:
        timing_mode = "auto"

    inpaint_backend = get("inpaint_backend", "none")
    if inpaint_backend not in {"none", "opencv", "lama_onnx"}:
        inpaint_backend = "none"

    damage_mask = get("damage_mask", "balanced")
    if damage_mask not in {"conservative", "balanced", "aggressive"}:
        damage_mask = "balanced"

    return {
        "model_version": model_version,
        "device": device,
        "weight": weight,
        "restore_mode": restore_mode,
        "timing_mode": timing_mode,
        "only_center_face": parse_bool(get("only_center_face", "false")),
        "scratch_inpaint": parse_bool(get("scratch_inpaint", "false")),
        "inpaint_backend": inpaint_backend,
        "damage_mask": damage_mask,
        "lama_model": str(resolve_model_path(get("lama_model", str(DEFAULT_LAMA_MODEL)))),
        "output_dir": str(resolve_output_dir(get("output_dir", "outputs/webapp"))),
    }


def run_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.status = "waiting"
        job.log.append("Waiting for the local inference slot.")

    with inference_lock:
        with jobs_lock:
            job.status = "running"
            job.started_at = time.time()
            job.log.append("Starting restoration pipeline.")

        script = VIDEO_SCRIPT if job.media_kind == "video" else SCRIPT
        command = [
            str(PYTHON),
            str(script),
            "--input",
            str(job.input_path),
            "--output",
            str(job.output_path),
            "--restore-mode",
            str(job.params["restore_mode"]),
            "--model-version",
            str(job.params["model_version"]),
            "--device",
            str(job.params["device"]),
            "--weight",
            str(job.params["weight"]),
        ]
        if job.media_kind == "video":
            command.extend(["--timing-mode", str(job.params["timing_mode"])])
        if job.params["only_center_face"]:
            command.append("--only-center-face")
        if job.params["scratch_inpaint"]:
            command.append("--scratch-inpaint")
        command.extend(
            [
                "--inpaint-backend",
                str(job.params["inpaint_backend"]),
                "--damage-mask",
                str(job.params["damage_mask"]),
                "--lama-model",
                str(job.params["lama_model"]),
            ]
        )

        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                clean = line.rstrip()
                with jobs_lock:
                    job.log.append(clean)
                    match = re.search(r"detected_faces=(\d+) restored_faces=(\d+)", clean)
                    if match:
                        job.detected_faces = int(match.group(1))
                        job.restored_faces = int(match.group(2))
                    frame_total = re.search(r"video_frames_total=(\d+)", clean)
                    if frame_total:
                        job.total_frames = int(frame_total.group(1))
                    frame_progress = re.search(r"video_frame=(\d+)/(\d+)", clean)
                    if frame_progress:
                        job.processed_frames = int(frame_progress.group(1))
                        job.total_frames = int(frame_progress.group(2))
                    face_totals = re.search(
                        r"video_detected_faces_total=(\d+) video_restored_faces_total=(\d+)",
                        clean,
                    )
                    if face_totals:
                        job.detected_faces = int(face_totals.group(1))
                        job.restored_faces = int(face_totals.group(2))
            return_code = process.wait()
            with jobs_lock:
                job.ended_at = time.time()
                if return_code == 0 and job.output_path.exists():
                    job.status = "done"
                    job.log.append("Inference complete.")
                else:
                    job.status = "error"
                    job.error = f"Inference failed with exit code {return_code}."
        except Exception as exc:  # noqa: BLE001 - expose local tool errors to the UI.
            with jobs_lock:
                job.status = "error"
                job.error = str(exc)
                job.ended_at = time.time()
                job.log.append(job.error)


class Handler(BaseHTTPRequestHandler):
    server_version = "GFPGANLocal/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/":
            self.serve_file(STATIC_DIR / "index.html")
        elif path.startswith("/static/"):
            self.serve_file(STATIC_DIR / path.removeprefix("/static/"))
        elif path.startswith("/api/jobs/"):
            self.handle_job_status(path.rsplit("/", 1)[-1])
        elif path.startswith("/files/jobs/"):
            self.handle_job_file(path)
        elif path.startswith("/files/uploads/"):
            self.serve_file(UPLOAD_DIR / path.rsplit("/", 1)[-1])
        elif path.startswith("/files/results/"):
            self.serve_file(DEFAULT_RESULT_DIR / path.rsplit("/", 1)[-1])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/":
            self.serve_file(STATIC_DIR / "index.html", head_only=True)
        elif path.startswith("/static/"):
            self.serve_file(STATIC_DIR / path.removeprefix("/static/"), head_only=True)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path == "/api/infer":
            self.handle_infer()
        elif urlparse(self.path).path == "/api/select-output-dir":
            self.handle_select_output_dir()
        elif urlparse(self.path).path == "/api/select-lama-model":
            self.handle_select_lama_model()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def handle_job_status(self, job_id: str) -> None:
        with jobs_lock:
            job = jobs.get(job_id)
            payload = job.as_dict() if job else {"error": "job not found"}
        self.send_json(payload, HTTPStatus.OK if job else HTTPStatus.NOT_FOUND)

    def handle_select_output_dir(self) -> None:
        script = 'POSIX path of (choose folder with prompt "选择修复图片输出目录")'
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            message = (exc.stderr or "folder selection cancelled").strip()
            self.send_json({"error": message}, HTTPStatus.BAD_REQUEST)
            return

        path = result.stdout.strip().rstrip("/")
        self.send_json({"path": path}, HTTPStatus.OK)

    def handle_select_lama_model(self) -> None:
        script = 'POSIX path of (choose file with prompt "选择 LaMa ONNX 模型")'
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            message = (exc.stderr or "file selection cancelled").strip()
            self.send_json({"error": message}, HTTPStatus.BAD_REQUEST)
            return

        self.send_json({"path": result.stdout.strip()}, HTTPStatus.OK)

    def handle_job_file(self, path: str) -> None:
        parts = path.strip("/").split("/")
        if len(parts) != 4 or parts[:2] != ["files", "jobs"] or parts[3] not in {"input", "output"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        job_id = parts[2]
        with jobs_lock:
            job = jobs.get(job_id)
            file_path = None
            if job:
                file_path = job.input_path if parts[3] == "input" else job.output_path
        if not job or file_path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.serve_exact_file(file_path)

    def handle_infer(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0") or "0")
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self.send_json({"error": "file is missing or larger than 2GB"}, HTTPStatus.BAD_REQUEST)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(content_length),
            },
        )
        image = form["image"] if "image" in form else None
        if image is None or not getattr(image, "file", None):
            self.send_json({"error": "image or video file is required"}, HTTPStatus.BAD_REQUEST)
            return

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        params = parse_params(form)
        if params["inpaint_backend"] == "lama_onnx":
            lama_model = Path(str(params["lama_model"]))
            if not lama_model.is_file():
                self.send_json(
                    {
                        "error": (
                            f"LaMa 模型不存在：{lama_model}。"
                            "请下载 lama_fp32.onnx，或在页面中选择已有模型文件。"
                        )
                    },
                    HTTPStatus.BAD_REQUEST,
                )
                return
        output_dir = Path(str(params["output_dir"]))
        output_dir.mkdir(parents=True, exist_ok=True)

        job_id = uuid.uuid4().hex[:12]
        suffix = safe_suffix(getattr(image, "filename", "input.png"))
        media_kind = media_kind_from_suffix(suffix)
        input_path = UPLOAD_DIR / f"{job_id}{suffix}"
        output_path = output_dir / f"{job_id}.mp4" if media_kind == "video" else output_dir / f"{job_id}.png"
        with input_path.open("wb") as fh:
            while True:
                chunk = image.file.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)

        job = Job(id=job_id, input_path=input_path, output_path=output_path, params=params, media_kind=media_kind)
        with jobs_lock:
            jobs[job_id] = job
        thread = threading.Thread(target=run_job, args=(job_id,), daemon=True)
        thread.start()
        self.send_json(job.as_dict(), HTTPStatus.ACCEPTED)

    def serve_file(self, path: Path, head_only: bool = False) -> None:
        resolved = path.resolve()
        allowed_roots = [STATIC_DIR.resolve(), UPLOAD_DIR.resolve(), DEFAULT_RESULT_DIR.resolve()]
        if not any(resolved == root or root in resolved.parents for root in allowed_roots):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        self.serve_exact_file(resolved, head_only=head_only)

    def serve_exact_file(self, path: Path, head_only: bool = False) -> None:
        resolved = path.resolve()
        if not resolved.exists() or not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(resolved.stat().st_size))
        self.end_headers()
        if head_only:
            return
        with resolved.open("rb") as fh:
            self.wfile.write(fh.read())

    def send_json(self, payload: dict[str, object], status: HTTPStatus) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8787
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Serving GFPGAN local UI at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
