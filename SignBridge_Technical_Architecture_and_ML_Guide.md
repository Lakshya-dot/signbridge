# SignBridge v4.4 — Complete A-to-Z Technical, Machine Learning & Architecture Guide

**Project Title:** SignBridge: Closed-Loop Bidirectional Indian Sign Language (ISL) Communication Studio  
**Course:** Machine Learning End-Semester Capstone (`23RAI303`)  
**Institution:** Department of Robotics & Artificial Intelligence (RAI), Amrita Vishwa Vidyapeetham  
**Authors:** Lakshya Yarlagadda (`BL.EN.U4RAE24063`) & Eshaan Sai (`BL.EN.U4RAE24064`)  
**Course Evaluator:** Dr. Prakash Marimuthu K.  
**GitHub Repository:** https://github.com/Lakshya-dot/signbridge  

---

## 1. Executive Summary & Evolution (Baseline → SignBridge v4.4)

Over **7 million people in India** use Indian Sign Language (ISL), while certified interpreters are rarely available at **hospital triage desks, police stations, and bus counters**.

* **Milestone 1 (`legacy_baseline/`):** Started as an open-loop static hand-landmark classifier (`isl_detection.py`, `keypoint.csv`, TensorFlow `model.h5`) recognizing only isolated hand shapes into single English tokens with zero reverse communication.
* **Final Capstone (`SignBridge/` v4.4):** Rebuilt from the ground up into a **bidirectional, pure-white web communication studio** supporting **36 ISL classes** (`35` active conversational/hospital/police/bus signs + `IDLE`), **symmetric Left & Right hand tracking**, dual live-switchable **Random Forest & SVM (RBF)** classifiers over an **89-dimensional kinematic manifold**, **English / Hindi / Telugu / Tamil** native-script translation, browser **Speak Aloud** (`gTTS` MP3 + Web Speech), **Search Sign to Reply Back** (visual Hand Diagrams + real ISL GIFs), live microphone **Speech-to-Text**, **Learn ISL Game Mode**, and **timestamped dialogue saving**.

---

## 2. Complete Technology Stack ("What Did We Use & How Was Everything Built?")

| Layer | Technology / Library / File | Exact Role in SignBridge v4.4 |
| :--- | :--- | :--- |
| **Core Runtime** | Python `3.10.11` | Primary runtime for vision, ML training, audio I/O, and web server. |
| **Computer Vision & Capture** | OpenCV (`cv2 >= 4.8.0`), NumPy (`>= 1.24.0`) | Webcam capture (`1280×720`), mirror selfie flip, downscaling (`480×270`), JPEG encoding (`q=82`), skeleton rendering. |
| **3D Skeletal Perception** | Google MediaPipe Tasks (`0.10.14`):<br>`hand_landmarker.task` & `pose_landmarker.task` | Extracts **21×3** 3D coordinates per hand (both Left & Right) and **3×3** upper-body anchors (`Nose`, `Left Shoulder`, `Right Shoulder`) in `RunningMode.VIDEO`. |
| **Machine Learning & Math** | Scikit-Learn (`>= 1.3.0`), Joblib (`>= 1.3.0`), SciPy (`>= 1.10.0`) | `StandardScaler`, `RandomForestClassifier` (220 trees), `SVC` (RBF Kernel, `C=18`), `MLPClassifier`, `StratifiedKFold`, `PCA`, confusion matrix & F1 metrics. |
| **Dataset Synthesis** | Custom Generator ([synthetic_data.py](SignBridge/src/synthetic_data.py)) | Builds **`9,360`** balanced, symmetric Left/Right 3D-augmented samples across **`36`** classes into `SignBridge/data/dataset.npz`. |
| **Visualization & PPT Plots** | Matplotlib (`>= 3.7.0`), Seaborn (`>= 0.12.0`), Python-PPTX | Exports `300 DPI` charts under `SignBridge/results/` (`model_comparison.png`, `confusion_matrix.png`, `feature_importance.png`, `pca_clusters.png`). |
| **Web Studio Backend & UI** | Flask (`>= 3.0.0`), HTML5 / CSS3 / JavaScript | Clean white web app (`SignBridge/web_dashboard.py`) serving MJPEG video stream, live REST APIs, telemetry meters, reply dictionary & save modals. |
| **Linguistics & Translation** | Custom Rule + CFG Engine ([grammar_engine.py](SignBridge/src/grammar_engine.py)) | Maps SOV ISL gloss streams to SVO English + **100% native-script Hindi (Devanagari), Telugu, Tamil** (zero English transliteration). |
| **Speech Output (TTS)** | `gTTS >= 2.5.0`, Browser `SpeechSynthesis`, `pyttsx3 >= 2.90` | `/api/tts_audio` generates cached MP3 voice in `en`, `hi`, `te`, `ta` directly in local or remote browsers; COM-safe `pyttsx3` supports offline HUD. |
| **Speech Input (STT)** | `SpeechRecognition >= 3.10.0`, `PyAudio >= 0.2.14` | Non-blocking background microphone listener ([speech_listener.py](SignBridge/src/speech_listener.py)) converting clerk replies into live deaf-readable subtitles. |
| **Remote Live Sharing** | Cloudflare Tunnel (`cloudflared 2026.11.2`) | Provides a persistent public HTTPS link without Serveo's 12-minute anonymous timeout. |

---

## 3. Dataset Design & Training Methodology ("What Dataset Did We Use & How Did We Train It?")

### 3.1 Why Raw Webcam Images or Legacy CSVs Alone Were Not Enough
1. **Missing Second Hand & Head Anchors:** Existing public keypoint CSVs (like `legacy_baseline/keypoint.csv`) only contain single-hand `x,y` shapes. They cannot tell whether a sign is at your **forehead (`FEVER` / `SICK`)**, **chin (`WATER`)**, **opposite shoulder (`POLICE`)**, **chest (`PLEASE` / `I`)**, or involve **two-hand contact (`HELP`, `HOSPITAL`, `DOCTOR`, `BUS`)**.
2. **MediaPipe Coordinate Mismatch & Camera FOV Bias:** Static photos captured from different camera webcams vary in focal length and depth `z`, and **raw webcam mirror flipping swaps Left vs Right hand appearance**.
3. **Reference ISL Media Assets Used:**
   - **Semantic Vocabulary & Real Human ISL GIFs (`SignBridge/static/sign_media/gifs/`):** Curated from public Indian Sign Language repositories (`food.gif`, `water.gif`, `help.gif`, `hospital.gif`, `police.gif`, `bus_traffic.gif`, `where.gif`, `what.gif`, `nice_meet.gif`, `please_sorry.gif`, `tomorrow.gif`, `wait_stop.gif`, `tired.gif`, `good_fine.gif`, `bad_no.gif`, `name_what.gif`) plus the ISL `A–Z` & `1–9` chart (`isl_alphabet_chart.png`) for the two-way visual guide.

### 3.2 How the Training Dataset (`SignBridge/data/dataset.npz`) Was Built
Instead of brittle pixel images, we engineered an **Anatomical 3D Kinematic Manifold Synthesizer** ([synthetic_data.py](SignBridge/src/synthetic_data.py)):
1. **36 Classes (`SIGNS_LIST` in `classes.json`):** `IDLE` + `35` active signs covering Greetings, Questions, Hospital/Emergency, Police Station, Bus Station, and Daily Survival.
2. **Exact Anatomical Hand Builder (`build_hand`):** Generates realistic 21-landmark hand skeletons using proper MediaPipe mirrored chirality (`sgn = +1` for Right hand vs `sgn = -1` for Left hand) and **wrist depth `z = 0.0` normalization** (matching MediaPipe `HandLandmarker` output).
3. **Left-Hand / Right-Hand 50/50 Symmetry Mirroring:** Every single-hand sign (`19` unimanual classes) has **`50%` Right-Hand samples** and **`50%` horizontally mirrored Left-Hand samples** ($x' = 1.0 - x$ into `left_hand` slot). Thus, whether a signer raises their left or right hand on a mirrored webcam, both classifiers recognize every 1-hand sign equally well.
4. **Realistic 3D Physical Augmentations (`260` samples × `36` classes = `9,360` feature vectors):**
   - **3D Euler Rotations ($\mathbf{R} = \mathbf{R}_z(\gamma)\mathbf{R}_y(\beta)\mathbf{R}_x(\alpha)$):** Random pitch, yaw, roll in `[-0.24, +0.24]` radians (`~±14°`) around wrist origin.
   - **Hand Size Scaling:** Random uniform factor in `[0.82, 1.18]` simulating hands closer/farther from camera.
   - **Pose & Sensor Noise:** Gaussian landmark noise (`σ = 0.011`) + head/shoulder anchor shift (`±0.04` normalized units) simulating user posture leaning + `4` distinct `IDLE` resting hand configurations.

### 3.3 Training Pipeline (`SignBridge/src/train_model.py`)
1. **Stratified Train/Test Split:** `80%` Training (`7,488` samples) / `20%` Held-out Test (`1,872` samples) using `stratify=y, random_state=42` so every class keeps an exact balanced share.
2. **Feature Standardization:** Fit `StandardScaler` exclusively on `X_train` (preventing data leakage into `X_test`) and persist `SignBridge/models/scaler.joblib`.
3. **Stratified K-Fold Cross Validation:** Validates generalization stability across multiple folds (`cv=5` for RF & MLP, `cv=3` fast kernel check for SVM) before training final models on all `7,488` training samples.
4. **Artifact Serialization:** Exports `rf_model.joblib`, `svm_model.joblib`, `scaler.joblib`, `classes.json`, `metrics_summary.json`, and 4 `300 DPI` PNG figures.

---

## 4. Glossary of All Machine Learning & Technical Terms Used in SignBridge

### 4.1 Support Vector Machine (SVM) with RBF Kernel (`SVC(C=18.0, kernel='rbf', gamma='scale', probability=True)`)
* **What is an SVM?** A supervised maximum-margin classifier that searches for optimal **separating hyperplanes** in feature space which maximize the geometric distance (**margin**) between the closest boundary samples (**support vectors**) of different sign classes.
* **Why Radial Basis Function (RBF) Kernel?** Linear hyperplanes cannot cleanly separate curved finger-angle clusters in 89-D space. The RBF kernel implicitly projects vectors into a smooth infinite-dimensional similarity space:
  $$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\!\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2\right)$$
* **Why `gamma='scale'`?** Sets $\gamma = \frac{1}{d \cdot \text{Var}(X_{\text{scaled}})}$ automatically (`d = 89`), preventing overly spiky (overfit) or overly flat decision regions.
* **Why `C = 18.0`?** `C` is the regularization penalty on margin violations. Increasing `C` from `10.0` to `18.0` tightens class boundaries around subtle directional pairs (`I` vs `YOU`, `HOSPITAL` vs `WHEN`) without sacrificing CV stability (`98.21%` CV, **`98.82%` Test Acc**).
* **Why `probability=True`?** Standard SVMs output signed distances to the hyperplane, not probabilities. Setting `probability=True` fits internal **Platt Scaling** (logistic sigmoid regression using 5-fold CV calibration) so SVM outputs smooth `0%–100%` class confidence bars (`predict_proba`) for the live telemetry meter and `tau=0.62` hold gate.
* **Multi-Class Handling (`One-vs-One`):** Scikit-Learn's `SVC` trains $\frac{36 \times 35}{2} = 630$ binary RBF sub-classifiers internally and combines votes/pairwise probabilities in **`~4.39 ms`** per frame.

### 4.2 Random Forest Classifier (`RandomForestClassifier(n_estimators=220, max_depth=None, min_samples_leaf=1)`)
* **What is a Random Forest?** An **ensemble learning (Bagging)** algorithm that builds `220` independent Decision Trees on random bootstrap subsets of the dataset (`n_samples`), considering only a random subset of features ($\sqrt{89} \approx 9$ features) at every node split, and averaging their leaf class distributions.
* **What is Gini Impurity (`Gini Split`)?** At each node, a tree chooses the feature threshold minimizing weighted Gini Impurity:
  $$G(S) = 1 - \sum_{k=1}^{36} p_k^2$$
  where $p_k$ is the fraction of class $k$ samples in split $S$ (`0.0` = 100% pure single sign).
* **Why `n_estimators=220` & `max_depth=None`?** Removing the depth-18 truncation and increasing trees to `220` lets deep branches separate edge-case hand angles cleanly, reducing variance while keeping leaf probabilities crisp (`98.48%` CV, **`98.29%` Test Acc**).
* **Why did we write `_fast_predict_proba()` in `live_dashboard.py`?** Calling `sklearn`'s `rf.predict_proba(1×89)` with `n_jobs=-1` adds `~97 ms` thread-pool overhead per single webcam frame! By traversing `est.tree_.apply(x32)` directly in Cython inside Python (`n_jobs=1`), RF inference drops to **`~1.5 ms`** (`>60×` speedup)!

### 4.3 Multi-Layer Perceptron (`MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300)`)
* A feedforward artificial neural network (`89 -> 128 -> 64 -> 36` neurons with ReLU activations and Adam optimizer) trained offline in `train_model.py` (`98.82%` CV, `98.66%` Test Acc, `0.28 ms` latency) to verify that the 89-D kinematic manifold is cleanly separable across tree-based, kernel-based, and neural paradigms.

### 4.4 `StandardScaler` (Z-Score Feature Standardization)
$$z_j = \frac{x_j - \mu_j}{\sigma_j}$$
Feature scales vary across `89` dimensions (e.g., cosine angles in `[-1, 1]`, finger extension ratios up to `~3.0`, presence bits `{0, 1}`). Euclidean distances in **SVM RBF**, **MLP**, and **PCA** would be dominated by high-variance columns without `StandardScaler`.

### 4.5 Stratified K-Fold Cross-Validation, Macro-F1 & Confusion Matrix
* **Stratified K-Fold:** Splits data into $K$ equal folds while guaranteeing every fold contains the exact `1/36` class proportion—preventing lucky/unlucky splits.
* **Precision, Recall & Macro-F1:**
  $$F_{1,k} = \frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}, \qquad \text{Macro-F1} = \frac{1}{36}\sum_{k=1}^{36} F_{1,k}$$
  Unlike raw accuracy, **Macro-F1 weights every single one of the 36 signs equally**, ensuring rare or tricky signs (`NO`, `POLICE`, `WHEN`, `NEED`) perform just as strongly as easy signs (`WHERE`, `GOOD`).
* **36×36 Confusion Matrix ([confusion_matrix.png](SignBridge/results/confusion_matrix.png)):** Heatmap where entry $(i, j)$ counts how often true class $i$ was predicted as class $j$; a clean diagonal confirms near-zero inter-class confusion.

### 4.6 Principal Component Analysis (`PCA(n_components=2)`)
Linear orthogonal projection that finds the top 2 uncorrelated axes of maximum variance in the scaled 89-D space, generating [pca_clusters.png](SignBridge/results/pca_clusters.png) to prove visually that distinct sign clusters (`I`, `YOU`, `WHERE`, `HELP`, `HOSPITAL`, `FEVER`, `PAIN`, `TODAY`) occupy well-separated topological manifolds.

### 4.7 Scale-Invariant 89-D Kinematic Feature Engineering ([feature_engine.py](SignBridge/src/feature_engine.py))
| Block | Indices | Features & Formula | Why It Matters |
| :--- | :---: | :--- | :--- |
| **Left Hand** | `0–36` (`37`) | 5 extension ratios, 15 joint cosine angles, 5 tip-wrist distances, 4 inter-finger spreads, 3 palm normal ($\hat{\mathbf{n}}$), aperture, pinch span, 3 index pointing unit dir | Captures complete posture & 3D facing orientation of Left hand regardless of distance/position. |
| **Right Hand** | `37–73` (`37`) | Exact symmetric 37-D kinematic geometry for Right hand | Enables symmetric 1-hand OR 2-hand modeling. |
| **Presence** | `74–75` (`2`) | Binary `[has_left_hand, has_right_hand]` | Partitions 1-hand vs 2-hand vs `IDLE` manifolds cleanly. |
| **Two-Hand Interaction** | `76–82` (`7`) | `inter_wrist`, `vert_diff`, `horiz_diff`, `index_dist`, `r_fist_dist`, `palm_align`, `pinky_span` (normalized by `ref_scale`) | Separates `HELP` (fist on palm), `HOSPITAL` (`+`), `WHEN` (tip touch), `MEET`, `PAIN`, `BUS`, `EMERGENCY`. |
| **Head / Pose Anchors** | `83–88` (`6`) | Left & Right `(wrist_y - nose_y, wrist_z - nose_z, index_y - nose_y)` | **Top Gini Features (`#85`, `#88` at `0.0391`):** Distinguishes forehead (`FEVER`/`SICK`) from chin (`WATER`) and chest (`PLEASE`). |

### 4.8 Anti-Chattering Pipeline, Confidence Boosting & Dual-Model Corroboration ([live_dashboard.py](SignBridge/live_dashboard.py))
1. **MediaPipe Optimization (`landmark_extractor.py`):** Uses `RunningMode.VIDEO` (temporal tracking reuse across frames instead of cold re-detection), `480×270` downscaling for `HandLandmarker`, and `320×180` throttled `PoseLandmarker` (`pose_interval=6` frames), plus selfie handedness inversion correction (`"Left" <-> "Right"` on flipped mirror frames).
2. **Dual-Classifier Corroboration:** Primary selected classifier (`Random Forest` or `SVM RBF`) populates Top-5 probabilities; if secondary classifier (`SVM`/`RF`) agrees (`>= 0.55`) and/or anatomical signature matches (`kin_sign == ml_sign`), Bayesian confidence bonuses (`+0.08` / `+0.06`, capped at `0.99`) yield **`89%–99%`** confidence on clean holds, while strong `IDLE` predictions (`>= 0.60`) prevent accidental commits.
3. **Anatomical Tie-Breaker (`match_anatomical_signature`):** Strictly resolves close depth/contact pairs (`I` vs `YOU`, `STOP` vs `WHAT`, `HOSPITAL` vs `WHEN`, `STOP` vs `PLEASE`/`POLICE`) without blindly overriding confident ML predictions on unrelated classes.
4. **4-Stage Stability State Machine:**
   * **Wrist Velocity Gate (`max_steady_speed = 0.028`):** Rejects frames while hands are actively moving (`MOVING (Hold still)`).
   * **Confidence Threshold (`tau = 0.62`):** Discards low-confidence transitions.
   * **5-Frame Strict Majority Filter (`freq >= 3/5`):** Smooths single-frame jitter.
   * **`0.85s` Steady Hold Bar + `1.20s` Refractory Cooldown:** Confirms intentional signs (`LOCKED`) and provides a clean `1.2s` window to change handshapes cleanly.

### 4.9 Context-Free Grammar (CFG) & Multilingual Speech Pipeline
* **ISL SOV → SVO Grammar ([grammar_engine.py](SignBridge/src/grammar_engine.py)):** Indian Sign Language follows **Subject–Object–Verb** without copulas (`HOSPITAL + WHERE`, `YOU + NAME + WHAT`). Our engine deduplicates tokens, resolves exact multi-word clinical/public-desk idioms, and renders pure native **Hindi (Devanagari)**, **Telugu**, and **Tamil** Unicode scripts.
* **Two-Way Speech & Captions:**
  * **Deaf → Hearing (`Speak Aloud`):** `/api/speak` selects `regional_translation` for Hindi/Telugu/Tamil (or English) and `/api/tts_audio` streams neural `gTTS` MP3 audio (`en`, `hi`, `te`, `ta`) straight to the browser `<audio>` player (with offline Web `speechSynthesis` + COM-safe `pyttsx3` fallback).
  * **Hearing → Deaf (`Press to Speak` + `Search Sign to Reply Back`):** Captures clerk speech via `SpeechRecognition` subtitles **or** guides the clerk step-by-step using `poses/*.png` Hand Diagrams so the deaf person sees the reply directly in ISL.

---

## 5. Observed Benchmarks Summary (Verified v4.4)

| Classifier | 5-Fold CV Accuracy | Held-Out Test Acc | Macro-F1 | CPU Inference Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (220 Trees)** | **98.48% (±0.34%)** | **98.29%** | **0.9828** | **~1.5 ms** (`_fast_predict_proba`) |
| **SVM (RBF Kernel, C=18.0)** | **98.21% (±0.29%)** | **98.82%** | **0.9882** | **~4.39 ms** (`predict`) |
| **MLP Classifier (128×64)** | **98.82% (±0.31%)** | **98.66%** | **0.9865** | **~0.28 ms** |

* **140-Case Left/Right + 3D Tilt Stress Test (`35` active signs × `4` conditions):** `140 / 140` (`100%`) across `Right Canonical` (`98.0% / 98.2%` avg conf), `Left-Hand Mirrored` (`97.8% / 98.1%` avg conf), `Right + Tilt & Noise` (`98.3% / 98.8%` avg conf), and `Left + Tilt & Noise` (`97.9% / 98.2%` avg conf).
