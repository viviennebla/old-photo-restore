import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from run_restore_pipeline import RestorePipeline

ROOT = Path(__file__).resolve().parent


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} is required but was not found in PATH")
    return path


def run_streamed(command: list[str], cwd: Path | None = None) -> None:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip(), flush=True)
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}")


def probe_json(input_path: Path, entries: list[str]) -> dict:
    command = [
        require_tool("ffprobe"),
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    for entry in entries:
        command.extend(["-show_entries", entry])
    command.extend(["-of", "json", str(input_path)])
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout or "{}")


def ratio_to_float(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        den = float(denominator)
        return float(numerator) / den if den else 0.0
    return float(value)


def usable_rate(stream: dict) -> str:
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = stream.get(key)
        if ratio_to_float(value) > 0:
            return value
    return "25/1"


def read_video_timing(input_path: Path) -> dict:
    stream_data = probe_json(
        input_path,
        [
            "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,time_base,duration,nb_frames,field_order",
            "format=duration",
        ],
    )
    streams = stream_data.get("streams") or [{}]
    stream = streams[0]
    frame_data = probe_json(
        input_path,
        ["frame=best_effort_timestamp_time,pkt_duration_time,interlaced_frame,repeat_pict,pict_type"],
    )
    frames = []
    for index, frame in enumerate(frame_data.get("frames") or [], start=1):
        raw_pts = frame.get("best_effort_timestamp_time")
        raw_duration = frame.get("pkt_duration_time")
        frames.append(
            {
                "index": index,
                "pts_time": float(raw_pts) if raw_pts not in {None, "N/A"} else None,
                "duration": float(raw_duration) if raw_duration not in {None, "N/A"} else None,
                "interlaced_frame": int(frame.get("interlaced_frame") or 0),
                "repeat_pict": int(frame.get("repeat_pict") or 0),
                "pict_type": frame.get("pict_type"),
            }
        )

    fallback_duration = 1.0 / max(ratio_to_float(usable_rate(stream)), 1.0)
    for idx, frame in enumerate(frames):
        if frame["duration"] and frame["duration"] > 0:
            continue
        next_pts = frames[idx + 1]["pts_time"] if idx + 1 < len(frames) else None
        pts = frame["pts_time"]
        if pts is not None and next_pts is not None and next_pts > pts:
            frame["duration"] = next_pts - pts
        else:
            frame["duration"] = fallback_duration

    durations = [round(float(frame["duration"]), 6) for frame in frames if frame["duration"]]
    unique_durations = sorted(set(durations))
    vfr_detected = len(unique_durations) > 1

    return {
        "stream": stream,
        "format": (stream_data.get("format") or {}),
        "frames": frames,
        "fps": usable_rate(stream),
        "vfr_detected": vfr_detected,
        "unique_frame_durations": unique_durations[:12],
        "frame_count": len(frames),
    }


def extract_frames(input_path: Path, frame_dir: Path) -> list[Path]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    pattern = frame_dir / "frame_%08d.png"
    command = [
        require_tool("ffmpeg"),
        "-hide_banner",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        str(pattern),
    ]
    print("stage=extract_frames", flush=True)
    run_streamed(command)
    return sorted(frame_dir.glob("frame_*.png"))


def restore_frames(
    source_frames: list[Path],
    restored_dir: Path,
    restore_mode: str,
    model_version: str,
    device: str,
    weight: float,
    only_center_face: bool,
    scratch_inpaint: bool,
    inpaint_backend: str,
    damage_mask: str,
    lama_model: Path | None,
) -> tuple[list[Path], int, int]:
    restored_dir.mkdir(parents=True, exist_ok=True)
    restored_frames = []
    detected_total = 0
    restored_total = 0
    total = len(source_frames)
    print(f"video_frames_total={total}", flush=True)
    print("video_restore_engine=in_process_model_cache", flush=True)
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

    for index, source in enumerate(source_frames, start=1):
        output = restored_dir / source.name
        print(f"video_frame={index}/{total}", flush=True)
        stats = pipeline.process_image(source, output)
        detected_total += stats.detected_faces
        restored_total += stats.restored_faces
        restored_frames.append(output)

    print(f"video_detected_faces_total={detected_total} video_restored_faces_total={restored_total}", flush=True)
    return restored_frames, detected_total, restored_total


def ffconcat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def write_concat_manifest(restored_frames: list[Path], timing_frames: list[dict], path: Path) -> None:
    lines = ["ffconcat version 1.0"]
    count = min(len(restored_frames), len(timing_frames))
    for index in range(count):
        duration = max(float(timing_frames[index].get("duration") or 0), 0.001)
        lines.append(f"file '{ffconcat_path(restored_frames[index])}'")
        lines.append(f"duration {duration:.9f}")
    if count:
        lines.append(f"file '{ffconcat_path(restored_frames[count - 1])}'")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mux_video(
    input_path: Path,
    restored_frames: list[Path],
    output_path: Path,
    timing: dict,
    timing_mode: str,
    work_dir: Path,
) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not restored_frames:
        raise RuntimeError("No restored frames were produced")

    use_vfr = timing_mode == "vfr" or (timing_mode == "auto" and timing["vfr_detected"])
    ffmpeg = require_tool("ffmpeg")
    video_options = [
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "copy",
        "-shortest",
        str(output_path),
    ]

    if use_vfr:
        concat_path = work_dir / "restored.ffconcat"
        write_concat_manifest(restored_frames, timing["frames"], concat_path)
        command = [ffmpeg, "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_path), "-i", str(input_path)]
        mode = "vfr"
    else:
        pattern = restored_frames[0].parent / "frame_%08d.png"
        command = [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-framerate",
            timing["fps"],
            "-i",
            str(pattern),
            "-i",
            str(input_path),
        ]
        mode = "cfr"

    print(f"stage=mux timing_mode={mode} fps={timing['fps']} vfr_detected={timing['vfr_detected']}", flush=True)
    try:
        run_streamed(command + video_options)
    except RuntimeError:
        print("audio_copy_failed=retry_aac", flush=True)
        retry_options = video_options.copy()
        audio_index = retry_options.index("-c:a")
        retry_options[audio_index + 1] = "aac"
        retry_options.insert(audio_index + 2, "-b:a")
        retry_options.insert(audio_index + 3, "192k")
        run_streamed(command + retry_options)
    return mode


def write_run_manifest(
    manifest_path: Path,
    input_path: Path,
    output_path: Path,
    timing: dict,
    restored_frames: list[Path],
    mux_mode: str,
    detected_faces: int,
    restored_faces: int,
) -> None:
    frames = []
    for frame, restored in zip(timing["frames"], restored_frames):
        frames.append(
            {
                "index": frame["index"],
                "pts_time": frame["pts_time"],
                "duration": frame["duration"],
                "restored_frame": str(restored),
            }
        )

    payload = {
        "input": str(input_path),
        "output": str(output_path),
        "mux_mode": mux_mode,
        "fps": timing["fps"],
        "vfr_detected": timing["vfr_detected"],
        "unique_frame_durations": timing["unique_frame_durations"],
        "stream": timing["stream"],
        "frame_count": len(restored_frames),
        "detected_faces": detected_faces,
        "restored_faces": restored_faces,
        "frames": frames,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest={manifest_path}", flush=True)


def run_video_pipeline(
    input_path: Path,
    output_path: Path,
    restore_mode: str,
    model_version: str,
    device: str,
    weight: float,
    only_center_face: bool,
    scratch_inpaint: bool,
    inpaint_backend: str,
    damage_mask: str,
    lama_model: Path | None,
    timing_mode: str,
    keep_work_dir: bool,
    max_frames: int | None,
) -> None:
    timing = read_video_timing(input_path)
    print(f"video_fps={timing['fps']}", flush=True)
    print(f"video_frames_probe={timing['frame_count']}", flush=True)
    print(f"video_vfr_detected={timing['vfr_detected']}", flush=True)
    print(f"video_field_order={timing['stream'].get('field_order', 'unknown')}", flush=True)

    temp_context = tempfile.TemporaryDirectory(prefix="restore-video-")
    work_dir = Path(temp_context.name)
    if keep_work_dir:
        work_dir = output_path.with_suffix("")
        work_dir = work_dir.parent / f"{work_dir.name}_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        temp_context.cleanup()

    try:
        source_frames = extract_frames(input_path, work_dir / "frames")
        if max_frames is not None:
            source_frames = source_frames[:max_frames]
            timing["frames"] = timing["frames"][:max_frames]
        restored_frames, detected_faces, restored_faces = restore_frames(
            source_frames,
            work_dir / "restored",
            restore_mode,
            model_version,
            device,
            weight,
            only_center_face,
            scratch_inpaint,
            inpaint_backend,
            damage_mask,
            lama_model,
        )
        mux_mode = mux_video(input_path, restored_frames, output_path, timing, timing_mode, work_dir)
        write_run_manifest(
            output_path.with_suffix(".manifest.json"),
            input_path,
            output_path,
            timing,
            restored_frames,
            mux_mode,
            detected_faces,
            restored_faces,
        )
        print(f"saved={output_path}", flush=True)
    finally:
        if not keep_work_dir:
            temp_context.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--restore-mode",
        choices=["face", "sr_keep", "sr_2x", "sr_4x", "sr_face_keep", "sr_face_2x", "sr_face_4x"],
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
    parser.add_argument("--timing-mode", choices=["auto", "cfr", "vfr"], default="auto")
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()

    run_video_pipeline(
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
        args.timing_mode,
        args.keep_work_dir,
        args.max_frames,
    )


if __name__ == "__main__":
    main()
