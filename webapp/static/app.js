const form = document.querySelector("#inferForm");
const imageInput = document.querySelector("#imageInput");
const fileName = document.querySelector("#fileName");
const inputPreview = document.querySelector("#inputPreview");
const outputPreview = document.querySelector("#outputPreview");
const inputVideo = document.querySelector("#inputVideo");
const outputVideo = document.querySelector("#outputVideo");
const inputPlaceholder = document.querySelector("#inputPlaceholder");
const outputPlaceholder = document.querySelector("#outputPlaceholder");
const statusPill = document.querySelector("#statusPill");
const runButton = document.querySelector("#runButton");
const outputDir = document.querySelector("#outputDir");
const chooseOutputDir = document.querySelector("#chooseOutputDir");
const inpaintBackend = document.querySelector("#inpaintBackend");
const inpaintFields = Array.from(document.querySelectorAll(".inpaint-field"));
const lamaFields = Array.from(document.querySelectorAll(".lama-field"));
const lamaModel = document.querySelector("#lamaModel");
const chooseLamaModel = document.querySelector("#chooseLamaModel");
const workflow = document.querySelector("#workflow");
const outputScale = document.querySelector("#outputScale");
const restoreMode = document.querySelector("#restoreMode");
const srModelField = document.querySelector("#srModelField");
const faceFields = Array.from(document.querySelectorAll(".face-field"));
const weight = document.querySelector("#weight");
const weightValue = document.querySelector("#weightValue");
const jobTitle = document.querySelector("#jobTitle");
const jobStats = document.querySelector("#jobStats");
const barFill = document.querySelector("#barFill");
const logBox = document.querySelector("#logBox");
const inputMeta = document.querySelector("#inputMeta");
const outputMeta = document.querySelector("#outputMeta");
const compareStage = document.querySelector("#compareStage");
const compareBase = document.querySelector("#compareBase");
const compareResultLayer = document.querySelector("#compareResultLayer");
const compareResult = document.querySelector("#compareResult");
const compareHandle = document.querySelector("#compareHandle");
const comparePlaceholder = document.querySelector("#comparePlaceholder");

let currentJobId = null;
let pollTimer = null;
let compareInputUrl = null;
let compareOutputUrl = null;
let splitRatio = 0.5;
let selectedMediaKind = "image";

function syncRestoreControls() {
  const flow = workflow.value;
  const scale = outputScale.value;
  const usesSr = flow !== "face";
  const usesFace = flow !== "sr";

  srModelField.classList.toggle("hidden", !usesSr);
  outputScale.closest(".field").classList.toggle("hidden", !usesSr);
  faceFields.forEach((field) => field.classList.toggle("hidden", !usesFace));

  if (flow === "face") {
    restoreMode.value = "face";
    return;
  }

  const scaleSuffix = scale === "keep" ? "keep" : scale;
  restoreMode.value = flow === "sr_face" ? `sr_face_${scaleSuffix}` : `sr_${scaleSuffix}`;
}

function syncInpaintControls() {
  const enabled = inpaintBackend.value !== "none";
  const usesLama = inpaintBackend.value === "lama_onnx";
  inpaintFields.forEach((field) => field.classList.toggle("hidden", !enabled));
  lamaFields.forEach((field) => field.classList.toggle("hidden", !usesLama));
}

function setImage(img, placeholder, url) {
  if (!url) {
    img.removeAttribute("src");
    img.classList.remove("ready");
    placeholder.style.display = "block";
    return;
  }
  img.src = url;
  img.classList.add("ready");
  placeholder.style.display = "none";
}

function setVideo(video, placeholder, url) {
  if (!url) {
    video.removeAttribute("src");
    video.classList.remove("ready");
    video.load();
    placeholder.style.display = "block";
    return;
  }
  video.src = url;
  video.classList.add("ready");
  placeholder.style.display = "none";
}

function setInputMedia(url, kind) {
  if (kind === "video") {
    setImage(inputPreview, inputPlaceholder, null);
    setVideo(inputVideo, inputPlaceholder, url);
    return;
  }
  setVideo(inputVideo, inputPlaceholder, null);
  setImage(inputPreview, inputPlaceholder, url);
}

function setOutputMedia(url, kind) {
  if (kind === "video") {
    setImage(outputPreview, outputPlaceholder, null);
    setVideo(outputVideo, outputPlaceholder, url);
    return;
  }
  setVideo(outputVideo, outputPlaceholder, null);
  setImage(outputPreview, outputPlaceholder, url);
}

function setCompareUnavailable(message) {
  setCompareBase(null);
  setCompareOutput(null);
  comparePlaceholder.textContent = message;
  comparePlaceholder.style.display = "block";
}

function setCompareBase(url) {
  if (url && compareInputUrl === url && compareBase.classList.contains("ready")) return;
  compareInputUrl = url;
  if (!url) {
    compareBase.removeAttribute("src");
    compareBase.classList.remove("ready");
    comparePlaceholder.textContent = "等待选择图片";
    comparePlaceholder.style.display = "block";
    setCompareOutput(null);
    return;
  }
  compareBase.src = url;
  compareBase.classList.add("ready");
  comparePlaceholder.textContent = "推理完成后启用滑动对比";
  comparePlaceholder.style.display = compareOutputUrl ? "none" : "block";
  compareBase.onload = () => {
    updateCompareLayout();
    updateSplitByRatio(splitRatio);
  };
}

function setCompareOutput(url) {
  if (url && compareOutputUrl === url && compareResultLayer.classList.contains("ready")) return;
  compareOutputUrl = url;
  if (!url) {
    compareResult.removeAttribute("src");
    compareResultLayer.classList.remove("ready");
    compareHandle.classList.remove("ready");
    compareStage.classList.remove("has-result");
    if (compareInputUrl) {
      comparePlaceholder.textContent = "推理完成后启用滑动对比";
      comparePlaceholder.style.display = "block";
    }
    return;
  }
  compareResult.src = url;
  compareResult.onload = () => {
    comparePlaceholder.style.display = "none";
    compareResultLayer.classList.add("ready");
    compareHandle.classList.add("ready");
    compareStage.classList.add("has-result");
    updateCompareLayout();
    updateSplitByRatio(splitRatio);
  };
}

function getImageRect() {
  const stageRect = compareStage.getBoundingClientRect();
  if (!compareBase.naturalWidth || !compareBase.naturalHeight) {
    return { left: 0, top: 0, width: stageRect.width, height: stageRect.height };
  }

  const imageRatio = compareBase.naturalWidth / compareBase.naturalHeight;
  const stageRatio = stageRect.width / stageRect.height;
  let width;
  let height;
  let left;
  let top;

  if (stageRatio > imageRatio) {
    height = stageRect.height;
    width = height * imageRatio;
    left = (stageRect.width - width) / 2;
    top = 0;
  } else {
    width = stageRect.width;
    height = width / imageRatio;
    left = 0;
    top = (stageRect.height - height) / 2;
  }

  return { left, top, width, height };
}

function updateCompareLayout() {
  const rect = getImageRect();
  compareStage.style.setProperty("--image-left", `${rect.left}px`);
  compareStage.style.setProperty("--image-top", `${rect.top}px`);
  compareStage.style.setProperty("--image-width", `${rect.width}px`);
  compareStage.style.setProperty("--image-height", `${rect.height}px`);
  updateSplitByRatio(splitRatio);
}

function updateSplit(clientX) {
  if (!compareInputUrl || !compareOutputUrl) return;

  const stageRect = compareStage.getBoundingClientRect();
  const imageRect = getImageRect();
  const rawX = clientX - stageRect.left;
  const x = Math.min(Math.max(rawX, imageRect.left), imageRect.left + imageRect.width);
  splitRatio = imageRect.width ? (x - imageRect.left) / imageRect.width : 0.5;
  applySplit(x, x - imageRect.left);
}

function updateSplitByRatio(ratio) {
  const imageRect = getImageRect();
  const clamped = Math.min(Math.max(ratio, 0), 1);
  const splitInImage = imageRect.width * clamped;
  const splitX = imageRect.left + splitInImage;
  applySplit(splitX, splitInImage);
}

function applySplit(splitX, splitInImage) {
  compareStage.style.setProperty("--split-x", `${splitX}px`);
  compareStage.style.setProperty("--split-in-image", `${splitInImage}px`);
}

function setBusy(isBusy) {
  runButton.disabled = isBusy;
  runButton.textContent = isBusy ? "处理中" : "开始处理";
}

function setProgress(status) {
  const widthByStatus = {
    queued: "12%",
    waiting: "24%",
    running: "68%",
    done: "100%",
    error: "100%",
  };
  barFill.style.width = widthByStatus[status] || "0%";
}

function renderJob(job) {
  selectedMediaKind = job.media_kind || selectedMediaKind;
  statusPill.textContent = job.status || "Idle";
  jobTitle.textContent = job.error ? `错误：${job.error}` : `任务 ${job.id || ""}`;
  setProgress(job.status);
  if (job.status === "running" && job.total_frames && job.processed_frames) {
    const ratio = Math.min(Math.max(job.processed_frames / job.total_frames, 0), 1);
    barFill.style.width = `${Math.round(24 + ratio * 70)}%`;
  }

  const stats = [];
  if (job.elapsed !== null && job.elapsed !== undefined) stats.push(`${job.elapsed}s`);
  if (job.total_frames && job.processed_frames) stats.push(`帧 ${job.processed_frames}/${job.total_frames}`);
  if (job.detected_faces !== null && job.detected_faces !== undefined) stats.push(`检测 ${job.detected_faces} 张脸`);
  if (job.restored_faces !== null && job.restored_faces !== undefined) stats.push(`修复 ${job.restored_faces} 张脸`);
  if (job.status === "done" && job.output_path) stats.push(`保存到 ${job.output_path}`);
  jobStats.textContent = stats.join(" / ");

  logBox.textContent = (job.log || []).join("\n");
  logBox.scrollTop = logBox.scrollHeight;

  if (job.input_url) {
    setInputMedia(job.input_url, selectedMediaKind);
    if (selectedMediaKind === "video") {
      setCompareUnavailable("视频任务使用下方播放器预览");
    } else {
      setCompareBase(job.input_url);
    }
  }
  if (job.output_url) {
    const outputUrl = `${job.output_url}?t=${Date.now()}`;
    setOutputMedia(outputUrl, selectedMediaKind);
    if (selectedMediaKind === "image") setCompareOutput(outputUrl);
    outputMeta.textContent = "完成";
  }

  if (job.status === "done" || job.status === "error") {
    setBusy(false);
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function pollJob() {
  if (!currentJobId) return;
  const response = await fetch(`/api/jobs/${currentJobId}`);
  const job = await response.json();
  renderJob(job);
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  selectedMediaKind = file.type.startsWith("video/") ? "video" : "image";
  const previewUrl = URL.createObjectURL(file);
  fileName.textContent = file.name;
  inputMeta.textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
  outputMeta.textContent = "";
  setInputMedia(previewUrl, selectedMediaKind);
  setOutputMedia(null, selectedMediaKind);
  if (selectedMediaKind === "video") {
    setCompareUnavailable("视频任务使用下方播放器预览");
  } else {
    setCompareBase(previewUrl);
    setCompareOutput(null);
  }
  jobTitle.textContent = selectedMediaKind === "video" ? "已选择视频" : "已选择图片";
  jobStats.textContent = "";
  logBox.textContent = "";
  setProgress("idle");
});

weight.addEventListener("input", () => {
  weightValue.textContent = Number(weight.value).toFixed(2);
});

workflow.addEventListener("change", syncRestoreControls);
outputScale.addEventListener("change", syncRestoreControls);
inpaintBackend.addEventListener("change", syncInpaintControls);
syncRestoreControls();
syncInpaintControls();

chooseOutputDir.addEventListener("click", async () => {
  const originalText = chooseOutputDir.textContent;
  chooseOutputDir.disabled = true;
  chooseOutputDir.textContent = "...";
  try {
    const response = await fetch("/api/select-output-dir", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "folder selection failed");
    outputDir.value = payload.path;
  } catch (error) {
    if (!String(error.message).toLowerCase().includes("cancel")) {
      jobTitle.textContent = `目录选择失败：${error.message}`;
    }
  } finally {
    chooseOutputDir.disabled = false;
    chooseOutputDir.textContent = originalText;
  }
});

chooseLamaModel.addEventListener("click", async () => {
  const originalText = chooseLamaModel.textContent;
  chooseLamaModel.disabled = true;
  chooseLamaModel.textContent = "...";
  try {
    const response = await fetch("/api/select-lama-model", { method: "POST" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "model selection failed");
    lamaModel.value = payload.path;
  } catch (error) {
    if (!String(error.message).toLowerCase().includes("cancel")) {
      jobTitle.textContent = `模型选择失败：${error.message}`;
    }
  } finally {
    chooseLamaModel.disabled = false;
    chooseLamaModel.textContent = originalText;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!imageInput.files[0]) return;
  syncRestoreControls();

  setBusy(true);
  statusPill.textContent = "Uploading";
  jobTitle.textContent = "上传中";
  jobStats.textContent = "";
  logBox.textContent = "";
  outputMeta.textContent = "";
  setOutputMedia(null, selectedMediaKind);
  if (selectedMediaKind === "image") setCompareOutput(null);
  setProgress("queued");

  const data = new FormData(form);
  data.set("only_center_face", document.querySelector("#onlyCenterFace").checked ? "true" : "false");
  data.set("scratch_inpaint", "false");

  try {
    const response = await fetch("/api/infer", { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "request failed");
    currentJobId = payload.id;
    renderJob(payload);
    pollTimer = setInterval(pollJob, 900);
  } catch (error) {
    statusPill.textContent = "Error";
    jobTitle.textContent = `错误：${error.message}`;
    setBusy(false);
    setProgress("error");
  }
});

compareStage.addEventListener("pointerdown", (event) => {
  compareStage.setPointerCapture(event.pointerId);
  updateSplit(event.clientX);
});

compareStage.addEventListener("pointermove", (event) => {
  if (event.buttons !== 1) return;
  updateSplit(event.clientX);
});

window.addEventListener("resize", () => {
  updateCompareLayout();
});
