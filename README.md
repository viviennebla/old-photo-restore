# Old Photo Restore

在本机修复老照片或短视频。可单独修复人脸、增强整幅画面，也可以把从原始尺寸图像修复的人脸贴回超分辨率背景。缺损补全可选 OpenCV 或 LaMa ONNX。

> 保留原件。模型可能生成原图中没有的纹理和五官细节。建议先对比原尺寸结果，再决定是否放大。

## 准备环境

以下命令在项目根目录执行，适用于 macOS 和 Python 3.10。网页后台固定使用 `work/envs/face-py310/bin/python`。视频处理需要在 PATH 中能找到 `ffmpeg` 和 `ffprobe`。

```bash
python3.10 -m venv work/envs/face-py310
source work/envs/face-py310/bin/activate
python -m pip install -r requirements.txt
# 可选，仅 LaMa 缺损补全需要
python -m pip install -r requirements-inpaint.txt
```

`requirements.txt` 记录开发环境中的主要依赖版本，未锁定所有间接依赖。BasicSR 1.4.2 有一处 torchvision 导入需要兼容处理。若出现 `No module named 'torchvision.transforms.functional_tensor'`，在刚创建的虚拟环境中执行以下命令，再用 `python run_restore_pipeline.py --help` 验证。

```bash
python - <<'PY'
import sysconfig
from pathlib import Path
path = Path(sysconfig.get_path("purelib")) / "basicsr/data/degradations.py"
old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
new = "from torchvision.transforms._functional_tensor import rgb_to_grayscale"
source = path.read_text()
if old in source:
    path.write_text(source.replace(old, new))
PY
```

## 模型准备

- 整图增强需要 [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)。创建 `work/models/` 目录，将权重放到 `work/models/RealESRGAN_x4plus.pth`。
- 首次使用人脸修复时，GFPGAN 会按需下载人脸模型、检测和解析权重。默认使用 [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth)，也可选择 v1.3。
- 可选的 [LaMa ONNX](https://huggingface.co/sapienkit/LaMa-ONNX/blob/main/lama_fp32.onnx) 放到 `work/models/lama_fp32.onnx`。轻微划痕也可选 OpenCV，无需该权重。

## 使用网页

```bash
./work/envs/face-py310/bin/python webapp/server.py
```

打开 [本地推理台](http://127.0.0.1:8787)，选择文件、处理流程和输出尺寸，开始处理。默认上传副本在 `work/webapp/uploads/`，结果在 `outputs/webapp/`。可在启动命令末尾指定其他端口。服务只供本机使用，未设置用户认证，请勿向公网开放。

## 使用命令行

激活上面的环境后，将输入文件名换成实际路径，输出使用新的文件名。

```bash
# 原尺寸整图增强与人脸融合
python run_restore_pipeline.py --input photo.jpg --output outputs/photo.png --restore-mode sr_face_keep

# 人脸修复前先尝试补全轻微划痕
python run_restore_pipeline.py --input photo.jpg --output outputs/repair.png --restore-mode face --inpaint-backend opencv --damage-mask conservative

# 仅修复视频中的人脸，自动选择时间轴模式
python run_restore_video.py --input clip.mp4 --output outputs/restored.mp4 --restore-mode face --timing-mode auto
```

| 模式 | 操作 |
| --- | --- |
| `face` | 只修复人脸，保持原尺寸 |
| `sr_keep`、`sr_2x`、`sr_4x` | 整图增强，分别输出原尺寸、2 倍、4 倍 |
| `sr_face_keep`、`sr_face_2x`、`sr_face_4x` | 整图增强后融合单独修复的人脸，默认保持原尺寸 |

默认 `--device auto` 优先使用 Apple MPS，否则使用 CPU。人脸权重参数默认为 `--weight 0.35`。处理合照时可用 `--only-center-face` 限定中心人脸。缺损检测范围可选 `conservative`、`balanced`、`aggressive`，注意检查白衣和高光是否被误判为缺损。

## 视频注意事项

[多帧视频修复选型与实测](docs/temporal-models.md)对比了 RealBasicVSR、FastDVDnet 和现有单帧模型，包含运动区域、邻帧信息与分段接缝测试。

[Apple M5 视频修复实测](docs/m5-video-restoration.md)记录了原版、半精度、Core ML 和跨帧缓存的速度与画质差异，以及逐帧修复的时序限制。实验后端尚未集成。

- 使用 FFmpeg 拆帧，复用同一套模型逐帧推理，再合成 H.264 视频。脚本优先复制原音轨，失败时尝试 AAC。输出旁的 `.manifest.json` 记录帧数、时间轴模式和人脸计数。
- 先截取几秒短片试跑。当前实现会在磁盘上保存全部原始帧和处理帧，`--max-frames` 在拆帧后才生效。默认结束后清理临时帧，`--keep-work-dir` 可用于排查问题。
- `sr_keep` 和 `sr_face_keep` 仍运行 4 倍超分模型，再缩回原尺寸。若只关心人脸，优先尝试 `face`。当前实现没有跨帧跟踪或时序平滑，运动镜头需检查闪烁和人脸一致性。
- 每帧人脸推理失败时，脚本可能回贴原人脸。检查日志中是否出现 `Failed inference for GFPGAN`，并抽查修复效果。

## 源码入口

- `run_restore_pipeline.py` 实现缺损检测、补全、整图增强、人脸检测与融合。
- `run_restore_video.py` 负责探测视频时间戳、拆帧、逐帧处理与合成。
- `run_gfpgan_sample.py` 和 `run_realesrgan_x4plus.py` 可分别试跑单个模型。
- `webapp/server.py` 提供本机任务队列，`webapp/static/` 提供操作界面。

仓库仅包含源码、说明和依赖清单。模型权重、照片、视频、输出和本地运行环境不随仓库分发。
