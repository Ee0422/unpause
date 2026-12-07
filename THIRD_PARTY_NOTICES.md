# Third-Party Notices & Attributions

Unpause is released under the [PolyForm Noncommercial License 1.0.0](LICENSE) for personal and non-commercial use. The project incorporates or integrates the following open-source libraries, pre-trained models, datasets, fonts, and cloud APIs.

---

## Pre-Trained Models & Datasets

### Speech Recognition & Voice Activity Detection
| Component | Author / Maintainer | License | Notes |
|---|---|---|---|
| **faster-whisper** | SYSTRAN | MIT | CTranslate2-accelerated inference engine for Whisper (`audio/`, `video_bridge/`). |
| **OpenAI Whisper** (`tiny.en`, `base.en`, `small.en`) | OpenAI | MIT | English speech-to-text models used for live notes and turn evaluation. |
| **Silero VAD v6** (`silero_vad_v6.onnx`) | Silero Team | MIT | Primary ONNX voice activity detector (`audio/features/vad.py`). |
| **webrtcvad** | John Wiseman / WebRTC | BSD-3-Clause | Optional fallback VAD in Linux/container environments. |

### Text-to-Speech (Interviewer Voice)
| Component | Author / Maintainer | License | Notes |
|---|---|---|---|
| **Kokoro-82M** (`kokoro-v1.0.fp16.onnx` / `kokoro-v1.0.int8.onnx`, `voices-v1.0.bin`) | hexgrad | Apache-2.0 | Open-weight TTS model cached locally in `video_bridge/.cache/kokoro/`. |
| **kokoro-onnx** | thewh1teagle | MIT | ONNX runtime wrapper and model releases for Kokoro. |
| **eSpeak NG** | eSpeak NG Contributors | GPL-3.0 | System phonemizer runtime installed in `Dockerfile` for Kokoro G2P. |

### Computer Vision, Face Landmarks & Framing / Outfit Check
| Component | Author / Maintainer | License | Notes |
|---|---|---|---|
| **MediaPipe Face Landmarker** (`@mediapipe/tasks-vision`, `mediapipe`, `face_landmarker.task`) | Google LLC | Apache-2.0 | 478 facial landmarks and 52 blendshapes running in-browser (`lib/browser-mediapipe.ts`) with Python fallback (`video/detectors.py`). |
| **DeepFashion2** dataset | Yuying Ge, Ruimao Zhang, Xiaogang Wang, Xiaoou Tang, Ping Luo | **Non-Commercial Research Only** | Dataset used to train the optional garment detector (`video/deepfashion2.onnx`). See mandatory citation below. |
| **YOLOv8n-DeepFashion2** (`dumbtintin/yolov8n-deepfashion2`) | Hugging Face contributor (`dumbtintin`) / Ultralytics YOLOv8 | AGPL-3.0 / Non-Commercial dataset terms | ONNX weights (`video/deepfashion2.onnx`) used for optional pre-session framing/outfit check. |
| **YOLOv8n-cls** (`yolov8n-cls.pt` via `ultralytics`) | Ultralytics | AGPL-3.0 | Optional ImageNet garment-classification fallback (`video/garments.py`). |

#### Mandatory DeepFashion2 Citation
> Yuying Ge, Ruimao Zhang, Xiaogang Wang, Xiaoou Tang, and Ping Luo. **"DeepFashion2: A Versatile Benchmark for Detection, Pose Estimation, Segmentation and Re-Identification of Clothing Images."** *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.

---

## Core Libraries, Runtimes & Services

| Component | Purpose | License / Terms |
|---|---|---|
| **Next.js** & **React** | Web frontend, studio UI, and API proxy routes | MIT |
| **Supabase** (`@supabase/ssr`, `@supabase/supabase-js`) | Optional authentication (Google OAuth + email/password) and Postgres RLS storage | MIT / Apache-2.0 |
| **FastAPI** & **Uvicorn** | Python practice backend (`video_bridge/server.py`) | MIT / BSD-3-Clause |
| **OpenCV** (`opencv-python-headless`) | Image decoding and video utilities | Apache-2.0 |
| **ONNX Runtime** | Local CPU inference for Silero VAD, Kokoro, and DeepFashion2 | MIT |
| **NumPy**, **SciPy**, **soundfile**, **pypdf** | Acoustic signal processing and resume PDF extraction | BSD-3-Clause / MIT |
| **Google Gemini API** (Flash / Flash-Lite) | Optional adaptive question generation, fast turn feedback, and post-session debriefs | Google API Terms |

---

## Typography

| Font | Designer | License |
|---|---|---|
| **Inter** | Rasmus Andersson | SIL Open Font License 1.1 |
| **Instrument Serif** | Rodrigo Fuenzalida | SIL Open Font License 1.1 |

---

## Acknowledgements

Originally created for the **YTL AI Lab Hackathon**.
