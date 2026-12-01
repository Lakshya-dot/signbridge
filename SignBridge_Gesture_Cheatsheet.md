# SignBridge v4.3 — Complete 35-Sign ISL Gesture Cheat Sheet

**Project:** SignBridge Bidirectional ISL Communication Studio (23RAI303)  
**Authors:** Lakshya Yarlagadda & Eshaan Sai | **Evaluator:** Dr. Prakash Marimuthu K  
**Model Vocabulary:** 36 Classes (35 Active ISL Signs + `IDLE` Rest State) | **Feature Space:** 89-D Kinematic & Anatomical Landmarks  

---

## Live Demo Timing & Accuracy Rules (Read First!)

1. **Motion Gate (Hold Still to Predict):** While your hands are moving into position, the HUD shows `MOVING (Hold still)`. Hold your hand(s) steady so wrist speed drops, letting the 5-frame strict majority filter (`>= 3/5` consistent frames) stabilize the sign.
2. **0.85s Green Hold Bar (`Hold steady`):** Keep the gesture steady for **0.85 seconds** until the progress bar turns green and commits the sign (`LOCKED`).
3. **1.20s Transition Cooldown:** After each committed sign, the system enters a **1.20s cooldown** so lowering or changing your hands into the next gesture will not misfire.
4. **1-Hand vs 2-Hand Separation:**
   - **1-Hand Signs (`YOU`, `I`, `YES`, `NO`, `GOOD`, `BAD`, `STOP`, `WHAT`, `POLICE`, etc.):** Keep your non-signing hand completely below camera view so the bimanual detector does not activate.
   - **2-Hand Signs (`WHERE`, `HELP`, `HOSPITAL`, `DOCTOR`, `BUS`, `MEDICINE`, `TODAY`, `MEET`, `WHEN`, etc.):** Bring **BOTH hands** cleanly into frame at chest/shoulder height.
5. **Random Forest vs SVM (RBF Kernel) Toggle:**
   - **`Random Forest` (Default — 99.31% test acc / 99.54% CV):** Fast tree ensemble (`~1.3 ms` tree traversal), forgiving of slight natural camera/hand variation.
   - **`SVM (RBF Kernel)` (99.46% test acc / 99.61% CV):** Stricter curved decision boundary in scaled 89-D feature space — great for separating very close finger shapes like `I` vs `YOU`, `HOSPITAL` vs `WHEN`, or `STOP` vs `WHAT`.
6. **Quick Recovery:** Click **Undo Last** (or press `[BACKSPACE]`/`[B]` in OpenCV HUD) to remove an accidental gloss immediately.

---

## Confusable Sign Pairs Fixed in v4.3 (Quick Distinction Guide)

| Pair | Key Difference to Show Clearly on Camera |
| :--- | :--- |
| **`I`** vs **`YOU`** | **`I`**: Point index **inward across/toward your chest** (`1-Hand`). <br>**`YOU`**: Point index **straight forward toward the camera lens** (`1-Hand`). |
| **`STOP`** vs **`WHAT`** | **`STOP`**: Open hand held **vertically upright**, fingers pointing to **ceiling**, palm pushing toward camera (`1-Hand`). <br>**`WHAT`**: Open hand held **horizontally**, palm facing **UPWARD to the ceiling** (`1-Hand`). |
| **`HOSPITAL`** vs **`WHEN`** vs **`MEET`** | **`HOSPITAL`**: Both index fingers **crossed at middle knuckles like a `+` sign** (`2-Hand`). <br>**`WHEN`**: Both index **fingertips touch horizontally tip-to-tip** (`2-Hand`). <br>**`MEET`**: Both index fingers **upright & vertical**, knuckles touching side-by-side (`2-Hand`). |
| **`YES`** vs **`GOOD`** vs **`NO`** | **`YES`**: Closed upright **fist** near shoulder/upper chest (`1-Hand`). <br>**`GOOD` / `OKAY`**: Clear **thumbs-up** (`1-Hand`). <br>**`NO`**: **Index + middle fingertips snapped against thumb** (`1-Hand`). |
| **`EMERGENCY`** vs **`BUS`** | **`EMERGENCY`**: Two fists raised **high near shoulders/head** (`2-Hand`). <br>**`BUS`**: Two fists held **mid-chest width apart** gripping a steering wheel (`2-Hand`). |

---

## 1. Basic Conversation, Greetings & Replies (15 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`I`** | **1-Hand** | Right index finger extended, other 4 curled; **point inward across/to center of chest**. | *"I."* / *"I am feeling sick."* / *"I need help."* |
| **`YOU`** | **1-Hand** | Right index finger extended, other 4 curled; **point straight forward at the camera lens**. | *"You."* / *"How are you?"* / *"Where are you?"* |
| **`YES`** | **1-Hand** | Right hand closed in an **upright fist** near shoulder/upper chest. | *"Yes, please."* / *"Yes, that is fine."* |
| **`NO`** | **1-Hand** | Pinch/snap **index & middle fingertips together against thumb** (bird-beak shape). | *"No, thank you."* / *"No, please stop."* |
| **`GOOD`** (`OKAY`) | **1-Hand** | Right fist with **THUMB pointing straight UP** at mid-chest level. | *"I am doing good."* / *"Yes, that is fine."* |
| **`BAD`** (`WRONG`) | **1-Hand** | Right fist with **THUMB pointing straight DOWN** at mid-chest level. | *"Something is wrong."* |
| **`STOP`** (`WAIT`) | **1-Hand** | Right palm completely open, **vertical**, fingers straight **up** to ceiling, palm facing camera. | *"Please stop."* / *"No, please stop."* |
| **`PLEASE`** | **1-Hand** | Open flat right palm placed **inward over center of chest**. | *"Could you please help me?"* / *"Water, please."* |
| **`THANK YOU`** | **1-Hand** | Flat right hand with **fingertips near chin/mouth**, moving smoothly forward toward listener. | *"Thank you very much."* / *"Thank you, doctor."* |
| **`NAME`** | **2-Hand** | Extend **index + middle fingers** on both hands and **tap/cross them near chest**. | *"What is your name?"* (`YOU + NAME + WHAT`) |
| **`HOW`** | **2-Hand** | Both hands curved/cupped side-by-side at chest height, rolling palms upward. | *"How are you?"* (`YOU + HOW`) |
| **`NICE`** | **2-Hand** | Left palm flat upward; **slide flat right palm forward over left palm**. | *"Nice to meet you."* (`NICE + MEET + YOU`) |
| **`MEET`** | **2-Hand** | Both index fingers extended **upright (vertical)**, brought together at chest center. | *"Nice to meet you."* / *"We will meet tomorrow."* |
| **`HAPPY`** | **2-Hand** | Both flat open palms held against chest facing inward, angled gently upward. | *"I am feeling happy."* |
| **`IDLE`** | **0 / Rest** | Hands lowered out of frame or relaxed down by sides (resets frame buffer). | *(Awaiting next sign)* |

---

## 2. Questions & Time Words (6 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`WHERE`** | **2-Hand** | Raise **BOTH open palms facing UPWARD to the ceiling** side-by-side at chest level. | *"Where are you?"* / *"Where is the nearest hospital?"* |
| **`WHAT`** | **1-Hand** | Hold **ONE open right palm facing UPWARD** at chest level (left hand out of frame). | *"What is that?"* / *"What is your name?"* |
| **`WHEN`** | **2-Hand** | Extend both index fingers horizontally and **touch their fingertips together at center**. | *"When will it be ready?"* / *"When will the bus arrive?"* |
| **`WHY`** | **1-Hand** | Form a **`Y` handshape** (thumb + pinky extended, 3 middle fingers curled) **high near temple/head**. | *"Why are you doing that?"* |
| **`TODAY`** (`NOW`) | **2-Hand** | Both hands form **`Y` shapes** (thumb + pinky out) or flat palms **downward** at lower chest. | *"I am sick today."* / *"I have a fever today."* |
| **`TOMORROW`** | **1-Hand** | Fist with **thumb extended near right cheek/jaw** (`A`/thumb hand high near face). | *"We will meet tomorrow."* |

---

## 3. Daily Needs & Desires (4 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`WATER`** | **1-Hand** | Raise **3 middle fingers (`W` shape: index, middle, ring)** near **chin**. | *"I need drinking water."* / *"Water, please."* |
| **`FOOD`** (`EAT`) | **1-Hand** | **Pinch all 5 fingertips together** and hold near **lips/mouth**. | *"I would like some food."* / *"Where can I find food?"* |
| **`WANT`** | **1-Hand** | Open hand with **all fingers gently curled inward like a claw**, palm up at chest. | *"I want some water, please."* / *"I want food."* |
| **`NEED`** | **1-Hand** | Index finger **bent into a sharp hook/question-mark shape** in front of chest (other fingers curled). | *"I need help."* / *"I need my medicine."* |

---

## 4. Hospitals, Doctors & Emergency Triage (9 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`HELP`** | **2-Hand** | **Flat left palm facing UP** + **closed right fist with thumb UP resting firmly on top**. | *"Please help me!"* / *"Doctor, please help me."* |
| **`HOSPITAL`** | **2-Hand** | Cross **both extended index fingers at middle joints like a `+` plus sign** in front of chest. | *"Where is the nearest hospital?"* |
| **`DOCTOR`** | **2-Hand** | Left arm/palm flat **upward**; tap **right index + middle fingertips onto left inner wrist** (pulse). | *"I need to see a doctor."* / *"Where can I find a doctor?"* |
| **`EMERGENCY`** | **2-Hand** | Raise **BOTH closed fists high near shoulder/head height** (`y` near shoulder/chin level). | *"Emergency! Please help me!"* |
| **`SICK`** | **1-Hand** | Touch **index/middle fingertips to your forehead/temple** (`1-Hand` near upper head). | *"I am feeling sick."* / *"I am sick today."* |
| **`FEVER`** | **1-Hand** | Place the **back of your open flat right hand against your forehead**. | *"I have a high fever."* / *"I have a fever today."* |
| **`PAIN`** | **2-Hand** | Point **both extended index fingers inward toward each other** at mid-chest with a small gap. | *"I am experiencing severe pain."* |
| **`MEDICINE`** | **2-Hand** | **Left palm flat UP**; press/rub **right thumb/curved fingertip into center of left palm**. | *"I need my medicine."* / *"Medicine, please."* |
| **`TIRED`** | **2-Hand** | Both open curved palms pressed inward against upper chest, fingers curled gently toward chest. | *"I am feeling very tired."* |

---

## 5. Police Stations & Bus / Transit Desks (2 Public-Desk Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`POLICE`** | **1-Hand** | Place your **open flat right hand across your chest/left shoulder badge position** (`1-Hand` high near left shoulder). | *"Where is the police station?"* / *"Please call the police!"* |
| **`BUS`** | **2-Hand** | Hold **BOTH closed fists side-by-side at mid-chest level** (`x ~ 0.35` & `0.65`) gripping a steering wheel. | *"Where is the bus station?"* / *"When will the bus arrive?"* |

---

## Live Presentation Demo Combos (Guaranteed High-Confidence Sequences)

| Scenario | Sign Sequence to Perform | Synthesized English (Also Native Hindi / Telugu / Tamil) |
| :--- | :--- | :--- |
| **1. Medical Emergency** | `HELP` → `EMERGENCY` | `"Emergency! Please help me!"` |
| **2. Hospital Triage** | `I` → `FEVER` → `TODAY` | `"I have a high fever today."` |
| **3. Asking for Hospital** | `HOSPITAL` → `WHERE` | `"Where is the nearest hospital?"` |
| **4. Asking for Doctor** | `DOCTOR` → `WHERE` | `"Where can I find a doctor?"` |
| **5. Police Desk** | `POLICE` → `WHERE` | `"Where is the police station?"` |
| **6. Bus Counter** | `BUS` → `WHERE` *(or `BUS` → `WHEN`)* | `"Where is the bus station?"` / `"When will the bus arrive?"` |
| **7. Basic Greeting** | `NICE` → `MEET` → `YOU` | `"Nice to meet you."` |
| **8. Name Question** | `YOU` → `NAME` → `WHAT` | `"What is your name?"` |
| **9. Two-Way Reply Demo** | Search **`YES`**, **`NO`**, **`OKAY`**, **`DOCTOR`**, or **`STOP`** in **Search Sign to Reply Back** | Displays the ISL GIF + skeleton pose diagram + camera verification so the hearing clerk replies cleanly in ISL, or clicks **Press to Speak** for live captions. |
