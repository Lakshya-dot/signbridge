# SignBridge v4.4 — Complete 35-Sign ISL Gesture Cheat Sheet

**Project:** SignBridge Bidirectional ISL Communication Studio (23RAI303)  
**Authors:** Lakshya Yarlagadda & Eshaan Sai | **Evaluator:** Dr. Prakash Marimuthu K  
**Model Vocabulary:** 36 Classes (35 Active ISL Signs + `IDLE` Rest State) | **Feature Space:** 89-D Kinematic & Anatomical Landmarks  

---

## Live Demo Timing & Accuracy Rules (Read First!)

1. **Both Left & Right Hands Supported (Symmetric v4.4):** Whether the camera detects **`Left Hand Active`** or **`Right Hand Active`**, all 19 single-hand signs work identically with either hand. Keep your other hand below the desk for 1-hand signs; raise BOTH hands into chest/shoulder view for 2-hand signs.
2. **Motion Gate + `0.85s` Green Hold + `1.20s` Cooldown:**
   - While moving hands into pose, wait for **`MOVING (Hold still)`** to clear, then keep steady for **`0.85s`** until the green bar hits `100%` (`LOCKED`).
   - Pause briefly during the **`1.20s` cooldown** before changing into your next sign.
3. **Follow the `Hand Diagram` Tab Inside the App:** Every sign in **Search Sign to Reply Back** and **Browse All 35 Signs** now opens on its exact trained **`Hand Diagram`** (`poses/<SIGN>.png`) so what you see matches 1-to-1 with what the ML classifier predicts.
4. **Random Forest vs SVM (RBF Kernel):** Toggle anytime on the top right:
   - **`Random Forest`** (default, fast tree ensemble): Great general real-time stability.
   - **`SVM (RBF Kernel)`**: Tighter non-linear decision boundary on close finger shapes (`I` vs `YOU`, `HOSPITAL` vs `WHEN`, `STOP` vs `WHAT`).
5. **Multilingual Speak Aloud (`English`, `हिन्दी`, `తెలుగు`, `தமிழ்`):** Select your target language pill and click **Speak Aloud** to synthesize spoken audio directly in your browser in that exact selected language.

---

## Quick Distinction Check (Do These Exactly as Listed)

| Confused Sign? | Exact Hand Shape That Triggers It 100% |
| :--- | :--- |
| **`WATER`** vs **`SICK`** | **`WATER`**: Raise **3 fingers (Index + Middle + Ring straight UP like a `'W'`)** in front of your chin (keep thumb & pinky curled down). <br>**`SICK`**: Touch your **index fingertip high on your FOREHEAD / TEMPLE** (above nose eye-line, NOT down near chin). |
| **`I`** vs **`YOU`** | **`I`**: Single index finger pointing **inward horizontally/back toward your chest** at chest height. <br>**`YOU`**: Single index finger pointing **straight forward toward the camera lens** at chest height. |
| **`STOP`** vs **`WHAT`** | **`STOP`**: One open flat palm held **vertically upright** (fingers pointing straight UP to ceiling facing camera). <br>**`WHAT`**: One open palm held **horizontally off to the side**, palm facing **UP to the ceiling**. |
| **`FEVER`** vs **`PLEASE`** | **`FEVER`**: Open flat hand **horizontally across your FOREHEAD** (above nose line). <br>**`PLEASE`**: Open flat upright palm **over the CENTER of your chest** (below nose line). |
| **`YES`** vs **`GOOD`** vs **`NO`** | **`YES`**: Closed upright **FIST** (all 5 fingers curled) near shoulder height. <br>**`GOOD` / `OKAY`**: Fist with **THUMB straight UP** at mid-chest. <br>**`NO`**: Extend **ONLY index + middle fingers pinched against thumb** (ring & pinky curled). |
| **`HOSPITAL`** vs **`WHEN`** vs **`MEET`** | **`HOSPITAL`**: Both index fingers **crossed at middle knuckles like `+`**. <br>**`WHEN`**: Both index **fingertips touching tip-to-tip horizontally**. <br>**`MEET`**: Both index fingers held **parallel upright vertically** side-by-side. |
| **`EMERGENCY`** vs **`BUS`** | **`EMERGENCY`**: Both fists raised **HIGH near shoulders / head**. <br>**`BUS`**: Both fists held **wide at MID-CHEST** like holding a steering wheel. |

---

## 1. Basic Conversation, Greetings & Replies (15 Classes incl. `IDLE`)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`I`** | **1-Hand** | Index finger extended, other 4 curled; **point inward across/toward center of chest**. | *"I."* / *"I am feeling sick."* / *"I need help."* |
| **`YOU`** | **1-Hand** | Index finger extended, other 4 curled; **point straight forward at the camera lens**. | *"You."* / *"How are you?"* / *"Where are you?"* |
| **`YES`** | **1-Hand** | Closed **upright FIST** (all 5 fingers curled) near shoulder/upper chest. | *"Yes, please."* / *"Yes, that is fine."* |
| **`NO`** | **1-Hand** | Extend **index + middle fingers pinched to thumb tip**; ring & pinky curled. | *"No, thank you."* / *"No, please stop."* |
| **`GOOD`** (`OKAY`) | **1-Hand** | Fist with **THUMB pointing straight UP** at mid-chest level. | *"I am doing good."* / *"Yes, that is fine."* |
| **`BAD`** (`WRONG`) | **1-Hand** | Fist with **THUMB pointing straight DOWN** at mid-chest level. | *"Something is wrong."* |
| **`STOP`** (`WAIT`) | **1-Hand** | Open flat palm **vertically upright** (fingers straight **up** to ceiling, palm forward). | *"Please stop."* / *"No, please stop."* |
| **`PLEASE`** | **1-Hand** | Open flat palm held upright over **center of chest**. | *"Could you please help me?"* / *"Water, please."* |
| **`THANK YOU`** | **1-Hand** | Flat open hand near **chin/mouth**, angled smoothly forward away from face. | *"Thank you very much."* / *"Thank you, doctor."* |
| **`NAME`** | **2-Hand** | Extend **index + middle fingers** on both hands and bring/tap them at chest. | *"What is your name?"* (`YOU + NAME + WHAT`) |
| **`HOW`** | **2-Hand** | Both hands curved/cupped side-by-side at chest level facing upward. | *"How are you?"* (`YOU + HOW`) |
| **`NICE`** | **2-Hand** | Lower palm flat upward; **slide upper flat palm over it at chest center**. | *"Nice to meet you."* (`NICE + MEET + YOU`) |
| **`MEET`** | **2-Hand** | Both index fingers extended **upright (vertical)** side-by-side at chest center. | *"Nice to meet you."* / *"We will meet tomorrow."* |
| **`HAPPY`** | **2-Hand** | Both flat open palms held upright side-by-side on chest. | *"I am feeling happy."* |
| **`IDLE`** | **0 / Rest** | Hands lowered below waist / out of camera view. | *(Awaiting next sign)* |

---

## 2. Questions & Time Words (6 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`WHERE`** | **2-Hand** | **Both open palms facing UPWARD** side-by-side at mid-chest level. | *"Where are you?"* / *"Where is the nearest hospital?"* |
| **`WHAT`** | **1-Hand** | **One open palm held horizontally off to the side**, facing **UPWARD**. | *"What is that?"* / *"What is your name?"* |
| **`WHEN`** | **2-Hand** | Extend both index fingers and **touch fingertips horizontally tip-to-tip**. | *"When will it be ready?"* / *"When will the bus arrive?"* |
| **`WHY`** | **1-Hand** | **`Y` handshape** (ONLY thumb + pinky extended) **high near temple/upper chest**. | *"Why are you doing that?"* |
| **`TODAY`** (`NOW`) | **2-Hand** | Both hands form **`Y` shapes** (thumb + pinky out) or flat palms **downward** at chest. | *"I am sick today."* / *"I have a fever today."* |
| **`TOMORROW`** | **1-Hand** | Fist with **thumb extended forward beside right/left cheek**. | *"We will meet tomorrow."* |

---

## 3. Daily Needs & Desires (4 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`WATER`** | **1-Hand** | Raise **3 middle fingers (`W` shape: index, middle, ring straight UP; thumb & pinky curled)** beside/below chin. | *"I need drinking water."* / *"Water, please."* |
| **`FOOD`** (`EAT`) | **1-Hand** | **Pinch all 5 fingertips tightly together** pointing up near **mouth**. | *"I would like some food."* / *"Where can I find food?"* |
| **`WANT`** | **1-Hand** | Curved/clawed fist palm up at lower chest level. | *"I want some water, please."* / *"I want food."* |
| **`NEED`** | **1-Hand** | Index finger **bent into a sharp hook** at chest level (other fingers curled). | *"I need help."* / *"I need my medicine."* |

---

## 4. Hospitals, Doctors & Emergency Triage (9 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`HELP`** | **2-Hand** | **One flat palm UP** + **other closed fist resting firmly on top**. | *"Please help me!"* / *"Doctor, please help me."* |
| **`HOSPITAL`** | **2-Hand** | Cross **both extended index fingers at middle joints like a `+`**. | *"Where is the nearest hospital?"* |
| **`DOCTOR`** | **2-Hand** | One palm flat upward; tap **two fingers of other hand onto inner wrist** (pulse). | *"I need to see a doctor."* / *"Where can I find a doctor?"* |
| **`EMERGENCY`** | **2-Hand** | Raise **both closed fists HIGH near shoulder / head height**. | *"Emergency! Please help me!"* |
| **`SICK`** | **1-Hand** | Touch **index/middle fingertips high to your FOREHEAD / TEMPLE** (above nose line). | *"I am feeling sick."* / *"I am sick today."* |
| **`FEVER`** | **1-Hand** | Place open flat hand **horizontally across your FOREHEAD** (above nose line). | *"I have a high fever."* / *"I have a fever today."* |
| **`PAIN`** | **2-Hand** | Point **both extended index fingers inward toward each other** at chest level. | *"I am experiencing severe pain."* |
| **`MEDICINE`** | **2-Hand** | **One flat palm UP**; press **other thumb down onto center of open palm**. | *"I need my medicine."* / *"Medicine, please."* |
| **`TIRED`** | **2-Hand** | Both open curved palms dropped inward/downward on lower chest. | *"I am feeling very tired."* |

---

## 5. Police Stations & Bus / Transit Desks (2 Signs)

| Sign | Hands | Exact Hand Shape & Position | Example Output Sentence(s) |
| :--- | :---: | :--- | :--- |
| **`POLICE`** | **1-Hand** | Open flat hand placed **across chest onto your opposite shoulder badge spot**. | *"Where is the police station?"* / *"Please call the police!"* |
| **`BUS`** | **2-Hand** | Both closed fists held **wide at mid-chest height** gripping a steering wheel. | *"Where is the bus station?"* / *"When will the bus arrive?"* |

---

## Live Presentation Demo Combos

| Scenario | Sign Sequence to Perform | Synthesized Output |
| :--- | :--- | :--- |
| **1. Medical Emergency** | `HELP` → `EMERGENCY` | `"Emergency! Please help me!"` |
| **2. Hospital Triage** | `I` → `FEVER` → `TODAY` | `"I have a high fever today."` |
| **3. Asking for Hospital** | `HOSPITAL` → `WHERE` | `"Where is the nearest hospital?"` |
| **4. Asking for Doctor** | `DOCTOR` → `WHERE` | `"Where can I find a doctor?"` |
| **5. Police Desk** | `POLICE` → `WHERE` | `"Where is the police station?"` |
| **6. Bus Counter** | `BUS` → `WHERE` *(or `BUS` → `WHEN`)* | `"Where is the bus station?"` / `"When will the bus arrive?"` |
| **7. Basic Greeting** | `NICE` → `MEET` → `YOU` | `"Nice to meet you."` |
| **8. Name Question** | `YOU` → `NAME` → `WHAT` | `"What is your name?"` |
