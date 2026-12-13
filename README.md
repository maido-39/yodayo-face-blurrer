# yodayo-face-blurrer

Hides faces in a video. It segments **only the face region** (not a rectangle), grows it slightly,
and covers it with a Gaussian blur plus Gaussian noise. Audio is copied unchanged.
GUI (time slider, live preview, sliders) and `--headless` command line. GPU with CPU fallback.

영상 속 얼굴을 가립니다. 사각형이 아니라 **얼굴 윤곽만** 분할해 조금 넓힌 뒤 가우시안 블러와 노이즈로 덮습니다.
소리는 그대로 복사합니다. 화면(GUI)과 `--headless` 명령줄을 둘 다 지원하고, GPU 가 없으면 CPU 로 돕니다.

## How it works

1. **Detect** every frame with [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (low threshold 0.3).
2. **Track**: detections are linked over time into one track per face. A track is kept only if it has a
   confident detection (score ≥ the "detection threshold" slider, default 0.6, or ≥ 0.9 once) and is not a one-frame blip.
   Low-score detections inside a kept track are used. Gaps are interpolated and the track is extended
   `hold` frames before and after (so the first frame a face appears is covered too). Boxes are smoothed ±3 frames.
3. **Segment** the face with [BiSeNet face parsing](https://github.com/zllrunning/face-parsing.PyTorch)
   (skin, brows, eyes, nose, mouth, lips; hair, neck and clothes are excluded). The probability map is averaged over ±2 frames.
4. **Cover**: mask → grow by `offset` → soft `feather` edge → blur + noise. The noise texture is fixed to the face, so it does not flicker.

The GUI preview works on one frame at a time, so it does not include the temporal steps (2, and the ±2-frame averaging in 3).
The exported video can therefore differ slightly from the preview at face edges.

## Use

Download the release for your OS, unpack, keep the folder layout (`models/` next to the program), and make sure
`ffmpeg` and `ffprobe` are on `PATH` or next to the program.

```bash
./face_blur                                           # GUI
./face_blur --headless in.mp4 out.mp4 auto            # auto | gpu | cpu
```

Release folder layout:

```
face_blur[.exe]
models/face_detection_yunet_2023mar.onnx
models/bisenet_face_parsing.onnx
libonnxruntime_providers_*.so   (Linux)  |  onnxruntime.dll, DirectML.dll ... (Windows)
```

GPU: Windows uses DirectML (any DX12 GPU). Linux uses CUDA 12 + cuDNN 9 (they must be installed and on `LD_LIBRARY_PATH`).
If the GPU cannot be used, `auto` falls back to CPU. CPU is roughly 15x slower (1080x1920: about 1.4 fps on 8 cores vs about 20 fps on a desktop GPU).
Video encoding uses `h264_nvenc` / `h264_amf` / `h264_qsv` when available, else `libx264`.

## Build

```bash
cargo build --release
```

Models are not in git. Put them in `models/`:

- `face_detection_yunet_2023mar.onnx` from opencv_zoo (`models/face_detection_yunet/`).
- `bisenet_face_parsing.onnx`: download `79999_iter.pth` from the zllrunning/face-parsing.PyTorch README, then run
  `export_bisenet.py` inside a clone of that repo (needs `torch`; merge the external `.onnx.data` into one file with `onnx.save_model(..., save_as_external_data=False)` if your torch version writes one).
  A ready file is attached to the release.

## Licenses and limits

- Code: MIT (see `LICENSE`). YuNet: MIT. face-parsing.PyTorch: MIT.
- **The BiSeNet weights were trained on CelebAMask-HQ, whose terms are non-commercial research.** Check this before
  using the converted model in a commercial or monetized setting.
- This is visual obfuscation, not a guarantee of anonymity. Check the result: a face that is turned away, tiny,
  or covered may be missed, and skin elsewhere (a hand next to a leaving face) can be blurred. Also check for readable text, screens and voices in the video.
