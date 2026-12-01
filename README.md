# SignBridge v4.4: Bidirectional Assistive ISL Communication Studio

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange.svg)](https://developers.google.com/mediapipe)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-green.svg)](https://scikit-learn.org/)
[![Inference Latency](https://img.shields.io/badge/CPU%20Latency-1.5ms-brightgreen.svg)]()
[![Accuracy](https://img.shields.io/badge/SVM%20Test%20Acc-98.82%25-success.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **End-Semester Machine Learning Capstone (23RAI303)**  
> **Institution:** Department of Robotics & Artificial Intelligence (RAI), Amrita Vishwa Vidyapeetham  
> **Authors:** Lakshya Yarlagadda (`BL.EN.U4RAE24063`) & Eshaan Sai (`BL.EN.U4RAE24064`)  
> **Course Evaluator:** Dr. Prakash Marimuthu K.

---

## 1. Problem Statement & Core Innovation

Over **7 million individuals in India** rely on Indian Sign Language (ISL), yet certified interpreters remain severely inaccessible in critical public environments such as **hospital triage desks, police stations, and bus/railway counters**.

Traditional academic attempts treat sign language recognition as an **open-loop computer vision problem** (converting signs into text). However, a true conversation is bidirectional: **if the hearing interlocutor responds orally, the deaf individual is still left unable to understand the reply.**

**SignBridge v4.4** delivers a **Closed-Loop Bidirectional Assistive Communication Studio** (`SignBridge/web_dashboard.py`) that connects both speakers cleanly without requiring an interpreter or GPU:
1. **Deaf Signer → Hearing Clerk:** Webcam MediaPipe tracking (`RunningMode.VIDEO`) → 89-D Kinematic Features → Random Forest / SVM (RBF) + Corroborated Decision → `0.85s` Hold & `1.20s` Cooldown → Natural Sentence Synthesis (`English`, pure native `हिन्दी`, `తెలుగు`, `தமிழ்`) → Browser **Speak Aloud** (`gTTS` MP3 + Web Speech fallback).
2. **Hearing Clerk → Deaf Signer:** **Search Sign to Reply Back** (visual Hand Pose Diagrams + instructions + camera verification for replies like `OKAY`, `YES`, `NO`, `WAIT`, `DOCTOR`, `POLICE`, `BUS`, `MEDICINE`) **AND** live microphone **Press to Speak** captions.

---

## 2. Machine Learning Architecture & Experimental Results

Evaluated across **36 ISL classes** (`35` active signs + `IDLE`, **9,360 symmetric Left/Right-hand augmented samples**, **89 kinematic features**) using **Stratified Cross-Validation**:

| Algorithm | 5-Fold CV Accuracy | Test Accuracy | Macro-F1 Score | Single-Frame Inference |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest (220 Trees)** | **98.48% (±0.34%)** | **98.29%** | **0.9828** | **~1.5 ms** (`_fast_predict_proba`) |
| **SVM (RBF Kernel, C=18.0)** | **98.21% (±0.29%)** | **98.82%** | **0.9882** | **~4.39 ms** (`predict`) |
| **MLP Classifier (128×64)** | **98.82% (±0.31%)** | **98.66%** | **0.9865** | **~0.28 ms** |

* **Left/Right Hand Symmetry + 3D Tilt Stress Test:** Verified **`35/35`** (`140/140` total across Right Canonical, Left-Hand Mirrored, Right + `±10°` Tilt, and Left + `±10°` Tilt) with **`97.8%–98.8%` average confidence** across both RF-Hybrid and SVM-Hybrid modes.
* **Presentation Plots (`SignBridge/results/`):**
  - `model_comparison.png`: Model Accuracy & Macro-F1 Comparison
  - `confusion_matrix.png`: 36×36 Confusion Matrix Heatmap
  - `feature_importance.png`: Top-15 Discriminative Features out of 89-D Kinematic Space
  - `pca_clusters.png`: 2D PCA Cluster Projection

---

## 3. 36-Class ISL Vocabulary Coverage

| Category | Active Classes |
| :--- | :--- |
| **Greetings & Conversation** | `I`, `YOU`, `YES`, `NO`, `GOOD` (`OKAY`), `BAD`, `NAME`, `HOW`, `NICE`, `MEET`, `PLEASE`, `THANK YOU`, `HAPPY`, `STOP` |
| **Questions & Time** | `WHAT`, `WHERE`, `WHEN`, `WHY`, `TODAY`, `TOMORROW` |
| **Hospital & Emergency** | `HELP`, `HOSPITAL`, `DOCTOR`, `EMERGENCY`, `SICK`, `FEVER`, `PAIN`, `MEDICINE`, `TIRED` |
| **Police, Bus & Daily Needs** | `POLICE`, `BUS`, `WATER`, `FOOD`, `WANT`, `NEED` |
| **Rest / Idle State** | `IDLE` |

---

## 4. Quick Start & Execution

### 1. Installation
Ensure Python 3.10+ is installed, then install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive White Web Studio (Recommended)
```bash
python run_web_dashboard.py
```
Or double-click **`start_web_studio.bat`**, then open `http://127.0.0.1:5000`.

### 3. Share Remotely with Teammates (Optional Public HTTPS Tunnel)
While `run_web_dashboard.py` is running, forward port `5000` with Cloudflare Tunnel (`cloudflared`):
```bash
cloudflared tunnel --url http://127.0.0.1:5000
```

### 4. Standalone OpenCV Desktop HUD Fallback
```bash
python run_signbridge.py
```
Or double-click **`start_signbridge.bat`**.

---

## 5. Key Project Documents & Structure

```text
Indian-Sign-Language-Detection-main/
├── SignBridge/
│   ├── live_dashboard.py              # Multimodal ML engine, motion gate, hold/cooldown & TTS state
│   ├── web_dashboard.py               # Accessible pure-white Flask Web App, reply guide & audio endpoints
│   ├── models/                        # Serialized scaler, RF (220 trees), SVM (RBF C=18), classes.json
│   ├── results/                       # Evaluation metrics & high-res PPT figures (300 DPI PNGs)
│   ├── static/sign_media/             # 35 Pose Reference PNGs, real ISL GIFs & A-Z Alphabet Chart
│   └── src/
│       ├── feature_engine.py          # 89-D Scale-Invariant Kinematic Manifold & symmetry rules
│       ├── grammar_engine.py          # CFG synthesis & pure Hindi / Telugu / Tamil scripts
│       ├── landmark_extractor.py      # RunningMode.VIDEO MediaPipe hand & throttled pose tracker
│       ├── speech_listener.py         # Asynchronous microphone SpeechRecognition listener
│       ├── synthetic_data.py          # 36-class symmetric Left/Right 3D augmented generator (9,360 samples)
│       ├── train_model.py             # Stratified K-Fold training, evaluation & plot generator
│       └── tts_speaker.py             # COM-safe asynchronous pyttsx3 speech worker
├── SignBridge_Technical_Architecture_and_ML_Guide.md   # Deep-dive ML rationale, 89-D math & viva Q&A
├── SignBridge_Gesture_Cheatsheet.md                    # Complete 35-sign live demo cheat sheet
├── SignBridge_EndSem_Final_Presentation.pptx           # Capstone presentation deck
├── requirements.txt
├── run_web_dashboard.py
└── start_web_studio.bat
```
