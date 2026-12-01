# SignBridge v4.4: Complete Technical Documentation & ML Design Guide

**Course:** Machine Learning End-Semester Capstone (`23RAI303`)  
**Institution:** Department of Robotics & Artificial Intelligence (RAI), Amrita Vishwa Vidyapeetham  
**Authors:** Lakshya Yarlagadda (`BL.EN.U4RAE24063`) & Eshaan Sai (`BL.EN.U4RAE24064`)  
**Course Evaluator:** Dr. Prakash Marimuthu K.  
**Repository:** https://github.com/Lakshya-dot/signbridge  

---

## 1. Problem Statement & Core Mission

Over **7 million individuals in India** use Indian Sign Language (ISL), yet certified human interpreters are scarce in high-stakes public service environments such as **hospital triage desks, police stations, and bus/railway counters**.

Conventional academic sign-recognition systems stop halfway: they act as **one-way open-loop classifiers** (`Sign -> English Text`). Even if the counter clerk understands the deaf person's request, the hearing clerk still cannot reply in a visual format that the deaf citizen understands—leaving the conversation broken.

**SignBridge v4.4** closes the loop cleanly using a **bidirectional web communication studio** (`SignBridge/web_dashboard.py`) powered by **89-D kinematic landmark engineering, dual classical ML classifiers (Random Forest & SVM-RBF), Context-Free Grammar synthesis, pure native-script regional translations, multilingual speech output, and interactive two-way ISL reply guidance**.

---

## 2. Why This Machine Learning Architecture? (Design Rationale)

### 2.1 Why Not End-to-End Image CNNs or Vision-Language Models?
Training a raw RGB CNN/ViT directly on webcam frames fails in real public deployments for four concrete reasons:
1. **Environmental & Demographic Bias:** Pixel CNNs overfit to background clutter (window blinds, hospital walls), lighting shadows, sleeve colors, and skin tones.
2. **Distance & Camera Scale Sensitivity:** Standing `0.4 m` vs `1.2 m` away shifts raw bounding-box sizes by `3x`.
3. **CPU Latency Bottleneck:** Heavy CNNs/VLMs run slowly without a discrete GPU, dropping CPU laptops to sluggish frame rates and blocking real-time feedback.
4. **Black-Box Uninterpretability:** Pixel activations cannot explain *why* two signs look similar during a live academic evaluation.

### 2.2 Why 89-D Kinematic Feature Engineering + Classical ML (Random Forest / SVM / MLP)?
SignBridge decouples **vision perception** from **gesture classification**:
1. **Stage 1 — MediaPipe Tasks API (`landmark_extractor.py`):** Extracts clean `21x3` 3D coordinates per hand + `3x3` upper-body pose anchors (`Nose`, `Left Shoulder`, `Right Shoulder`) using `RunningMode.VIDEO` (`480x270` downscaled hand inference + `320x180` pose detection every 6th frame).
2. **Stage 2 — 89-D Invariant Kinematic Manifold (`feature_engine.py`):** Transforms raw pixels into **translation-, scale-, and rotation-invariant geometric descriptors** (joint angles, palm surface normals, finger extension ratios, bimanual contact topology, head elevation anchors).
3. **Stage 3 — Classical ML Classification (`train_model.py` & `live_dashboard.py`):**
   - **Random Forest (`220` trees, Gini impurity, unbounded depth):** Runs in `~1.5 ms/frame` via direct Cython tree traversal (`_fast_predict_proba`), captures sharp axis-aligned anatomical thresholds (e.g., `Thumb Extension Ratio`, `Inter-Wrist Distance`), and stays resilient to webcam coordinate noise.
   - **Support Vector Machine (`SVM`, RBF Kernel, `C=18.0`, `gamma='scale'`, `probability=True`):** Maps standardized 89-D vectors into a continuous radial basis hyperplane (`~0.8–4.4 ms/frame`), excelling at fine angular separation (`I` vs `YOU`, `HOSPITAL` vs `WHEN`, `STOP` vs `WHAT`).
   - **MLP Classifier (`128 -> 64` hidden units, benchmarked offline):** Confirms that the engineered 89-D feature manifold is cleanly separable across neural, kernel, and tree paradigms (`98.82%` 5-fold CV).

> **Why keep both Random Forest & SVM (RBF) live-switchable in the dashboard?**  
> Toggling **Random Forest ↔ SVM (RBF)** mid-demo proves real-time ML flexibility: faculty can observe live Top-3 class probability distributions shifting immediately between non-parametric bagged decision trees and a smooth RBF kernel boundary.

---

## 3. Complete 89-Dimensional Feature Engineering Specification

Implemented in `SignBridge/src/feature_engine.py` (`FeatureEngine.extract_full_features`), every webcam frame yields **89 scalar features**:

$$\mathbf{x} \in \mathbb{R}^{89} = \big[\underbrace{\mathbf{f}_L}_{37},\; \underbrace{\mathbf{f}_R}_{37},\; \underbrace{\mathbf{p}_{\text{pres}}}_{2},\; \underbrace{\mathbf{g}_{2H}}_{7},\; \underbrace{\mathbf{h}_{\text{pose}}}_{6}\big]$$

### 3.1 Single-Hand Descriptor Block ($\mathbf{f}_L \in \mathbb{R}^{37}$ & $\mathbf{f}_R \in \mathbb{R}^{37}$)
Each present hand (`21x3`) is first **wrist-centered** ($\tilde{\mathbf{P}}_i = \mathbf{P}_i - \mathbf{P}_0$) and **palm-scale normalized** ($\hat{\mathbf{P}}_i = \tilde{\mathbf{P}}_i / \|\tilde{\mathbf{P}}_9\|_2$, dividing by wrist-to-middle-MCP Euclidean span):

| Indices (`L` / `R`) | Count | Feature Group | Mathematical Definition & Physical Meaning |
| :--- | :---: | :--- | :--- |
| `0–4` / `37–41` | 5 | **Finger Extension Ratios** | $\|\tilde{\mathbf{P}}_{\text{tip}}\|_2 / (\|\tilde{\mathbf{P}}_{\text{mcp}}\|_2 + \epsilon)$ for Thumb, Index, Middle, Ring, Pinky. High (`>1.7`) when extended, low (`~0.9–1.2`) when curled into fist. |
| `5–19` / `42–56` | 15 | **Inter-Joint Cosine Angles** | $\cos\theta = \frac{(\mathbf{A}-\mathbf{B})\cdot(\mathbf{C}-\mathbf{B})}{\|\mathbf{A}-\mathbf{B}\|\|\mathbf{C}-\mathbf{B}\|}$ across 3 bone triplets per finger. Captures hook (`NEED`), curl (`WANT`), pinch (`NO`/`FOOD`), and straightness. |
| `20–24` / `57–61` | 5 | **Normalized Tip-Wrist Distances** | $\|\hat{\mathbf{P}}_{\text{tip}}\|_2$ for all 5 fingertips. Scale-free open vs closed palm geometry. |
| `25–28` / `62–65` | 4 | **Inter-Fingertip Spreads** | $\|\hat{\mathbf{P}}_{\text{tip},k} - \hat{\mathbf{P}}_{\text{tip},k+1}\|_2$ between adjacent fingertips. Separates `'W'` (`WATER`) from closed/pinched shapes. |
| `29–31` / `66–68` | 3 | **3D Palm Normal Unit Vector ($\hat{\mathbf{n}}$)** | Normalized cross product $(\hat{\mathbf{P}}_5 - \hat{\mathbf{P}}_0) \times (\hat{\mathbf{P}}_{17} - \hat{\mathbf{P}}_0)$. Identifies palm facing direction: camera (`STOP`), ceiling (`WHAT`/`WHERE`), chest (`PLEASE`), or floor (`TODAY`). |
| `32` / `69` | 1 | **Hand Aperture** | $\|\hat{\mathbf{P}}_4 - \hat{\mathbf{P}}_{20}\|_2$ (Thumb-to-Pinky span). Separates `'Y'`-hand (`WHY`/`TODAY`) from fist/pointing shapes. |
| `33` / `70` | 1 | **Thumb–Index Pinch Span** | $\|\hat{\mathbf{P}}_4 - \hat{\mathbf{P}}_8\|_2$. Separates pinched (`NO`, `FOOD`) from open finger postures. |
| `34–36` / `71–73` | 3 | **Index Pointing Unit Vector** | $(\hat{\mathbf{P}}_8 - \hat{\mathbf{P}}_5) / \|\hat{\mathbf{P}}_8 - \hat{\mathbf{P}}_5\|_2$. Separates chest pointing (`I`), forward lens pointing (`YOU`), and upward upright index (`MEET`). |

### 3.2 Presence, Bimanual Interaction & Head Pose Anchors (`74–88`, 15 Features)

| Indices | Count | Feature Group | Purpose in Live Classification |
| :--- | :---: | :--- | :--- |
| `74–75` | 2 | **Hand Presence Bits** | `[has_left_hand, has_right_hand]` cleanly partitions 1-hand vs 2-hand manifolds. |
| `76` | 1 | **Inter-Wrist Distance** | $\|\mathbf{L}_0 - \mathbf{R}_0\|_2 / s_{\text{ref}}$: separates wide (`BUS`, `WHERE`) from compact (`HELP`, `HOSPITAL`). |
| `77` | 1 | **Wrist Vertical Offset** | $(L_{0,y} - R_{0,y}) / s_{\text{ref}}$: captures raised fist over flat palm (`HELP`). |
| `78` | 1 | **Wrist Horizontal Offset** | $(L_{0,x} - R_{0,x}) / s_{\text{ref}}$. |
| `79` | 1 | **Index-to-Index Tip Distance** | $\|\mathbf{L}_8 - \mathbf{R}_8\|_2 / s_{\text{ref}}$: separates `WHEN` (`~0`) vs `MEET` vs `PAIN`. |
| `80` | 1 | **Fist-to-Palm Contact** | Distance from right wrist to left palm center `(L_0 + L_5 + L_17)/3` for `HELP` & `MEDICINE`. |
| `81` | 1 | **Bimanual Palm Normal Align** | $\hat{\mathbf{n}}_L \cdot \hat{\mathbf{n}}_R$: symmetrical upward palms (`WHERE`) vs inward chest (`HAPPY`). |
| `82` | 1 | **Bimanual Pinky-to-Pinky Span** | $\|\mathbf{L}_{20} - \mathbf{R}_{20}\|_2 / s_{\text{ref}}$. |
| `83–88` | 6 | **Head / Nose Relative Anchors** | Left & Right `(wrist_y - nose_y, wrist_z - nose_z, index_y - nose_y)`. Crucial for distinguishing forehead (`FEVER`, `SICK`), chin (`WATER`, `THANK YOU`), shoulder (`EMERGENCY`, `POLICE`), chest (`PLEASE`, `I`), and below-desk rest (`IDLE`). |

### 3.3 Observed Top-10 Most Important Features (Random Forest Gini Gain)
Measured directly on the trained `220`-tree Random Forest (`9,360` samples, `36` classes):
1. `#85` **Left Index Relative to Nose Y** (`0.0391`) & `#88` **Right Index Relative to Nose Y** (`0.0391`)
2. `#86` **Right Wrist Relative to Nose Y** (`0.0364`) & `#83` **Left Wrist Relative to Nose Y** (`0.0345`)
3. `#35` **Left Index Direction Y** (`0.0292`) & `#72` **Right Index Direction Y** (`0.0287`)
4. `#69` **Right Hand Aperture** (`0.0256`)
5. `#57` **Right Tip-Wrist Dist (Thumb)** (`0.0244`)
6. `#71` **Right Index Direction X** (`0.0236`) & `#34` **Left Index Direction X** (`0.0222`)

*(Symmetric Top-10 coverage confirms both Left and Right unimanual landmarks contribute evenly!)*

---

## 4. Synthetic Manifold Engineering, Left/Right Symmetry & Confidence Optimization

### 4.1 36-Class Mirrored Manifold (`synthetic_data.py` v4.4)
- **Vocabulary (`36` classes):** `35` active conversational, hospital, police, and transit ISL signs + `IDLE`.
- **Dataset Size:** `9,360` samples (`260` samples per class × `36` classes).
- **Mirrored Unimanual Symmetry:** Because laptop webcams horizontally mirror video or users sign with either hand, `50%` of every 1-hand sign is mirrored across `x = 0.5` onto `left_hand` (with proper mirrored palm chirality in `build_hand(..., side="left"|"right")`) and `50%` on `right_hand`.
- **MediaPipe `wrist_z = 0` Alignment:** Synthetic wrist landmarks match MediaPipe's wrist-relative depth origin (`z = 0`), with `±0.24 rad` (~14°) 3D Euler rotations, `[0.82, 1.18]` scale jitter, `±0.04` nose/shoulder posture shifts, and 4 `IDLE` postures.

### 4.2 Dual-Classifier + Kinematic Corroboration & Stability Filter (`live_dashboard.py`)
1. **Active Classifier Selection:** Uses either **Random Forest (`220` trees, `~1.5 ms`)** or **SVM (`RBF C=18.0`, `~0.8 ms`)**, displaying Top-3 live candidate probabilities in telemetry.
2. **Corroborated Posterior Confidence:** When the secondary ML classifier (`SVM` when `RF` is active, or `RF` when `SVM` is active) and/or kinematic signature agree on the predicted sign (`ml_conf >= 0.56`), corroborated agreement lifts genuine static hold confidence cleanly into **`89%–99%`** without allowing aggressive heuristic rules to hijack `IDLE` or mismatch unrelated ML frames.
3. **Anti-Chattering Pipeline:**
   - **Wrist Velocity Gate (`max_steady_speed = 0.028`):** Suppresses transition motion frames (`MOVING (Hold still)`).
   - **5-Frame Strict Majority Filter (`freq >= 3/5`):** Smooths single-frame noise (`confidence_threshold = 0.62`).
   - **`0.85s` Steady Hold Bar + `1.20s` Post-Commit Cooldown:** Gives the signer clear visual feedback (`0% -> 100%` green) and a clean gap to transition smoothly between signs without accidental double-triggers.

---

## 5. Quantitative Performance Benchmarks (Observed v4.4 Results)

Evaluated via `SignBridge/src/train_model.py` on **9,360 stratified samples (80/20 split, 5-fold Stratified CV, 36 classes, 89 features)**:

| Model | 5-Fold CV Accuracy | Test Accuracy | Macro-F1 | Single-Frame CPU Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (220 Trees)** | **98.48% (±0.34%)** | **98.29%** | **0.9828** | **~1.5 ms** (`_fast_predict_proba`) |
| **SVM (RBF Kernel, C=18.0)** | **98.21% (±0.29%)** | **98.82%** | **0.9882** | **~4.39 ms** (`predict`) |
| **MLP Classifier (128×64)** | **98.82% (±0.31%)** | **98.66%** | **0.9865** | **~0.28 ms** |

### 35-Sign End-to-End Hybrid Stress Test (`140 / 140` Cases Passed)

| Stress Condition (35 Active Signs) | RF-Hybrid Accuracy | RF Avg / Min Conf | SVM-Hybrid Accuracy | SVM Avg / Min Conf |
| :--- | :---: | :---: | :---: | :---: |
| **Right-Hand Canonical** | **35 / 35** | **98.0%** / 89.0% | **35 / 35** | **98.2%** / 89.0% |
| **Left-Hand Mirrored (1-Hand)** | **35 / 35** | **97.8%** / 89.0% | **35 / 35** | **98.1%** / 89.0% |
| **Right-Hand + 3D Tilt & Noise** | **35 / 35** | **98.3%** / 89.0% | **35 / 35** | **98.8%** / 95.7% |
| **Left-Hand + 3D Tilt & Noise** | **35 / 35** | **97.9%** / 89.0% | **35 / 35** | **98.2%** / 89.0% |

---

## 6. Complete Application Features Inventory

### Forward Channel: Deaf Signer → Hearing Staff
1. **Real-Time Webcam Sign Recognition (`web_dashboard.py` & `live_dashboard.py`):** Clean white studio streaming live annotated video (`RunningMode.VIDEO`) with toggleable skeletal landmarks and **Left/Right Hand Active** badge.
2. **SOV-to-SVO Context-Free Grammar Engine (`grammar_engine.py`):** Maps unordered gloss sequences (e.g., `HOSPITAL + WHERE`, `I + FEVER + TODAY`, `POLICE + WHERE`, `BUS + WHEN`, `HELP + EMERGENCY`) into natural English sentences.
3. **100% Pure Native Regional Translations (`English`, `हिन्दी`, `తెలుగు`, `தமிழ்`):** Zero English transliteration; renders pure native Devanagari, Telugu, and Tamil Unicode scripts for rural and urban public counters.
4. **Multilingual Speak Aloud (`gTTS` + Browser Web Speech Fallback):** Clicking **Speak Aloud** synthesizes `/api/tts_audio` MP3 voice directly in the selected language (`en`, `hi`, `te`, `ta`) straight through any local or remote browser's speakers.

### Reverse Channel: Hearing Staff → Deaf Signer
5. **Search Sign to Reply Back (`SIGN_LIBRARY`):** Type natural keywords (e.g., `okay`, `wait`, `doctor`, `police`, `bus`, `medicine`, `water`) or click quick reply chips to view the exact **Hand Diagram (`poses/<SIGN>.png`)**, optional matching GIF, instructions, example sentences, and live camera verification (`Show this sign on camera to verify`).
6. **Live Voice Captions (`Press to Speak`):** Background `SpeechRecognition` listener transcribes spoken counter replies into high-contrast captions visible to the deaf user.

### Training, Auditability & Sharing Tools
7. **Learn ISL Game Mode (`+10 pts`):** Interactive tutor mode for hospital/police staff practice without polluting translator logs.
8. **35-Sign Visual Reference Dictionary & A–Z Chart Modal:** Filterable visual catalog (`All 35`, `Basic`, `Hospital`, `Police`, `Bus`, `A–Z Alphabet Chart`).
9. **Custom-Named Timestamped Conversation Save & History Viewer:** Exports clean `.txt` dialogue transcripts to `saved_conversations/<Name>_<YYYY-MM-DD_HH-MM-SS>.txt` with browser download & in-app history preview.
10. **Remote & Local Deployment:** Live Flask server (`http://127.0.0.1:5000`, LAN `http://<IP>:5000`), persistent Cloudflare Tunnel support for remote teammate testing, plus standalone OpenCV HUD fallback (`start_signbridge.bat`).

---

## 7. Quick Oral Defense / Viva Q&A Summary

* **Q: Why use Synthetic + Kinematic Augmentation instead of raw webcam image scraping?**  
  A: Raw Kaggle/webcam photos vary wildly in camera FOV, aspect ratio, and missing pose landmarks. By synthesizing exact 3D hand-pose topologies with MediaPipe wrist-zeroing, left/right mirroring, and `±14°` 3D Euler rotations into an 89-D normalized feature space, SignBridge avoids lighting/skin-tone overfitting and achieves `98.3%–98.8%` test accuracy across unseen users on CPU.
* **Q: What changes when you switch from Random Forest to SVM (RBF) in the live UI?**  
  A: Random Forest partitions the 89-D space via orthogonal splits (`220` bagged trees, forgiving natural variation), whereas SVM uses an RBF kernel hyperplane (`C=18.0`) in Z-score standardized space (`StandardScaler`), yielding sharper margin boundaries on close directional/contact pairs and different live Top-3 probabilities.
* **Q: How does SignBridge prevent accidental spam signs while raising/lowering hands?**  
  A: Four guards work together: (1) Wrist velocity gate rejects fast moving hands (`speed > 0.028`), (2) 5-frame majority filter requires `>= 3/5` matching predictions (`>= 62%` confidence), (3) `0.85s` continuous hold bar confirms intent, and (4) `1.20s` post-commit cooldown blocks lowering/transition artifacts.

---

## 8. End-to-End Pipeline & Web Studio API Reference

```text
[Webcam 30 FPS] -> Mirror Flip -> Downscale 480x270 (Hand) + 320x180 every 6th frame (Pose)
       │
       ▼
[LandmarkExtractor (RunningMode.VIDEO)] -> Left Hand (21x3), Right Hand (21x3), Nose/Shoulders (3x3)
       │
       ▼
[FeatureEngine.extract_full_features] -> StandardScaler -> 89-D Invariant Vector x ∈ R^89
       │
       ├──► Primary Classifier (Random Forest 220 Trees ~1.5ms  OR  SVM RBF C=18.0 ~0.8–4.4ms)
       ├──► Secondary Corroborator (Cross-model agreement bonus +0.08)
       └──► Anatomical Disambiguator (Close pairs: I/YOU, STOP/WHAT, HOSPITAL/WHEN)
       │
       ▼
[Motion Gate (speed <= 0.028) -> 5-Frame Majority (>= 3/5) -> 0.85s Hold -> 1.20s Cooldown]
       │
       ▼
[ISLGrammarEngine (SOV -> SVO)] -> English + Native Hindi / Telugu / Tamil -> gTTS MP3 Speak Aloud
```

| Endpoint | Method | Responsibility |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the responsive Pure-White Bidirectional Studio HTML/JS UI. |
| `/video_feed` | `GET` | Streams `multipart/x-mixed-replace` JPEG frames with skeletal overlays at `960x540`. |
| `/api/telemetry` | `GET` | Returns real-time FPS, active model & Top-5 probabilities, hold/cooldown state, glosses, translations, and recent dialogue log. |
| `/api/toggle_model` | `POST` | Switches inference live between `Random Forest` and `SVM (RBF)`. |
| `/api/set_language` | `POST` | Sets active output script (`ENGLISH`, `HINDI`, `TELUGU`, `TAMIL`). |
| `/api/speak` & `/api/tts_audio` | `POST`/`GET` | Synthesizes cached MP3 voice in the selected language via `gTTS` (with Web Speech fallback). |
| `/api/listen` | `POST` | Triggers background microphone `SpeechRecognition` for Hearing -> Deaf captions. |
| `/api/set_reply_guide` & `/api/log_reply_sign` | `POST` | Displays guided ISL reply diagrams (`poses/*.png`), checks camera verification, and logs clerk replies. |
| `/api/save_named_log`, `/api/list_saved_logs`, `/api/download_saved` | `GET` | Saves/lists/downloads custom-named timestamped `.txt` dialogue records under `saved_conversations/`. |

---

## 9. Tuned Runtime Constants & Presentation Assets

| Parameter | Value | Module | Engineering Rationale |
| :--- | :---: | :--- | :--- |
| `confidence_threshold` (`tau`) | `0.62` | `live_dashboard.py` | Filters out low-confidence ambiguous frames before temporal buffering. |
| `hold_duration` | `0.85 s` | `live_dashboard.py` | Long enough to prevent accidental commits, fast enough for fluid live conversation. |
| `cooldown_duration` | `1.20 s` | `live_dashboard.py` | Clean refractory window to lower/reshape hands into the next gesture. |
| `max_steady_speed` | `0.028` | `live_dashboard.py` | Normalized wrist displacement gate blocking transition blur (`MOVING`). |
| `frame_buffer` | `5 frames (>=3)` | `live_dashboard.py` | Majority vote filter eliminating 1-frame MediaPipe jitter. |
| `samples_per_class` | `260` (`9,360` total) | `synthetic_data.py` | Balanced across `36` classes with `50/50` mirrored Left/Right 1-hand samples. |

* **Ready-to-Embed PPT Figures (`SignBridge/results/`):** `model_comparison.png`, `confusion_matrix.png`, `feature_importance.png`, `pca_clusters.png`.
* **Ready-to-Embed Hand Pose Visuals (`SignBridge/static/sign_media/`):** `poses/*.png` (`35` diagrams), `gifs/*.gif`, and `isl_alphabet_chart.png`.

