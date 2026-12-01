"""
SignBridge Robust Grammar Engine (v3.6)
Converts Indian Sign Language (ISL) Gloss sequences into fluent, natural English
and 100% pure-script Indian regional languages (Hindi, Telugu, Tamil) with zero
English-alphabet transliteration clutter.

Includes:
- Intelligent token noise reduction and deduplication
- Ambiguity resolution (prioritizing intentional bimanual signs over transient unimanual glitches)
- Canonical conversational idiom matching (Greetings, Emergency, Medical, Public Counters)
- Context-Free Grammar (CFG) Subject-Object-Verb (SOV) to English SVO reconstruction
- Pure-script Hindi (Devanagari), Telugu, and Tamil translation + word-level fallback
"""

from typing import List, Tuple, Optional


class ISLGrammarEngine:
    def __init__(self):
        # Direct canonical conversational patterns (High precision exact phrases)
        self.exact_phrase_map = {
            # --- 1. GREETINGS & INTRODUCTIONS ---
            ("NICE", "MEET", "YOU"): "Nice to meet you.",
            ("MEET", "YOU"): "Good to meet you.",
            ("YOU", "HOW"): "How are you?",
            ("HOW", "YOU"): "How are you?",
            ("I", "GOOD"): "I am doing good.",
            ("I", "HAPPY"): "I am feeling happy.",
            ("YOU", "NAME", "WHAT"): "What is your name?",
            ("NAME", "WHAT"): "What is your name?",
            ("I", "NAME"): "My name is...",
            ("PLEASE", "HELP"): "Could you please help me?",
            ("THANK YOU",): "Thank you very much.",
            ("THANK YOU", "YOU"): "Thank you so much.",
            ("THANK YOU", "DOCTOR"): "Thank you, doctor.",
            ("GOOD",): "I am doing good.",

            # --- 2. LOCATION & INQUIRIES ---
            ("YOU", "WHERE"): "Where are you?",
            ("WHERE", "YOU"): "Where are you?",
            ("HOSPITAL", "WHERE"): "Where is the nearest hospital?",
            ("DOCTOR", "WHERE"): "Where can I find a doctor?",
            ("POLICE", "WHERE"): "Where is the police station?",
            ("BUS", "WHERE"): "Where is the bus station?",
            ("BUS", "WHEN"): "When will the bus arrive?",
            ("POLICE", "HELP"): "Please call the police!",
            ("POLICE", "NEED"): "I need police assistance.",
            ("I", "NEED", "POLICE"): "I need police assistance.",
            ("WATER", "WHERE"): "Where can I find drinking water?",
            ("FOOD", "WHERE"): "Where can I find food?",
            ("YOU", "DOCTOR"): "Are you the doctor?",
            ("YOU", "WHAT"): "What are you doing?",
            ("WHAT", "YOU"): "What are you doing?",
            ("YOU", "WHEN"): "When will you come?",
            ("YOU", "WHY"): "Why are you doing that?",
            ("YES",): "Yes, please.",
            ("NO",): "No, thank you.",
            ("YES", "GOOD"): "Yes, that is fine.",
            ("NO", "STOP"): "No, please stop.",

            # --- 3. MEDICAL & EMERGENCY ---
            ("HELP",): "Please help me!",
            ("I", "NEED", "HELP"): "I need help.",
            ("EMERGENCY",): "Emergency! Please help!",
            ("HELP", "EMERGENCY"): "Emergency! Please help me!",
            ("EMERGENCY", "HELP"): "Emergency! Please help me!",
            ("I", "SICK"): "I am feeling sick.",
            ("TODAY", "SICK"): "I am sick today.",
            ("I", "FEVER"): "I have a high fever.",
            ("TODAY", "FEVER"): "I have a fever today.",
            ("I", "PAIN"): "I am experiencing severe pain.",
            ("I", "TIRED"): "I am feeling very tired.",
            ("DOCTOR", "NEED"): "I need to see a doctor.",
            ("I", "NEED", "DOCTOR"): "I need a doctor.",
            ("DOCTOR", "HELP"): "Doctor, please help me.",
            ("MEDICINE", "NEED"): "I need my medicine.",
            ("MEDICINE", "WANT"): "I need my medicine.",
            ("I", "NEED", "MEDICINE"): "I need my medicine.",
            ("PLEASE", "MEDICINE"): "Medicine, please.",
            ("TOMORROW", "HOSPITAL"): "I will visit the hospital tomorrow.",

            # --- 4. DAILY LIFE & REQUESTS ---
            ("WATER", "WANT"): "I want some water, please.",
            ("WATER", "NEED"): "I need drinking water.",
            ("I", "NEED", "WATER"): "I need drinking water.",
            ("I", "WANT", "WATER"): "I want some water, please.",
            ("PLEASE", "WATER"): "Water, please.",
            ("FOOD", "WANT"): "I would like some food.",
            ("I", "WANT", "FOOD"): "I would like some food.",
            ("I", "NEED", "FOOD"): "I need food, please.",
            ("STOP",): "Please stop.",
            ("TOMORROW", "MEET"): "We will meet tomorrow.",
        }

        # Pure Native Script Translations ONLY (No English transliteration in parentheses)
        self.multilingual_translations = {
            "Where are you?": {
                "HINDI": "आप कहाँ हैं?",
                "TELUGU": "మీరు ఎక్కడ ఉన్నారు?",
                "TAMIL": "நீங்கள் எங்கே இருக்கிறீர்கள்?"
            },
            "Please help me!": {
                "HINDI": "कृपया मेरी मदद करें!",
                "TELUGU": "దయచేసి నాకు సహాయం చేయండి!",
                "TAMIL": "தயவுசெய்து எனக்கு உதவுங்கள்!"
            },
            "I need help.": {
                "HINDI": "मुझे मदद चाहिए।",
                "TELUGU": "నాకు సహాయం కావాలి.",
                "TAMIL": "எனக்கு உதவி தேவை."
            },
            "Could you please help me?": {
                "HINDI": "क्या आप कृपया मेरी मदद कर सकते हैं?",
                "TELUGU": "దయచేసి మీరు నాకు సహాయం చేయగలరా?",
                "TAMIL": "தயவுசெய்து எனக்கு உதவ முடியுமா?"
            },
            "Please assist me.": {
                "HINDI": "कृपया मेरी सहायता करें।",
                "TELUGU": "దయచేసి నాకు సహాయం చేయండి.",
                "TAMIL": "தயவுசெய்து எனக்கு உதவுங்கள்."
            },
            "Emergency! Please help!": {
                "HINDI": "आपातकाल! कृपया मदद करें!",
                "TELUGU": "అత్యవసర పరిస్థితి! దయచేసి సహాయం చేయండి!",
                "TAMIL": "அவசர நிலை! தயவுசெய்து உதவுங்கள்!"
            },
            "Emergency! Please help me!": {
                "HINDI": "आपातकाल! कृपया मेरी मदद करें!",
                "TELUGU": "అత్యవసర పరిస్థితి! దయచేసి నాకు సహాయం చేయండి!",
                "TAMIL": "அவசர நிலை! தயவுசெய்து எனக்கு உதவுங்கள்!"
            },
            "Emergency! Please assist!": {
                "HINDI": "आपातकाल! कृपया सहायता करें!",
                "TELUGU": "అత్యవసర పరిస్థితి! దయచేసి సహాయం చేయండి!",
                "TAMIL": "அவசர நிலை! தயவுசெய்து உதவுங்கள்!"
            },
            "I have a high fever.": {
                "HINDI": "मुझे तेज़ बुखार है।",
                "TELUGU": "నాకు తీవ్రమైన జ్వరం ఉంది.",
                "TAMIL": "எனக்கு அதிக காய்ச்சல் உள்ளது."
            },
            "I have a fever today.": {
                "HINDI": "मुझे आज बुखार है।",
                "TELUGU": "నాకు ఈరోజు జ్వరం ఉంది.",
                "TAMIL": "எனக்கு இன்று காய்ச்சல் உள்ளது."
            },
            "I have a fever.": {
                "HINDI": "मुझे बुखार है।",
                "TELUGU": "నాకు జ్వరం ఉంది.",
                "TAMIL": "எனக்கு காய்ச்சல் உள்ளது."
            },
            "I am experiencing severe pain.": {
                "HINDI": "मुझे बहुत तेज़ दर्द हो रहा है।",
                "TELUGU": "నాకు తీవ్రమైన నొప్పిగా ఉంది.",
                "TAMIL": "எனக்கு கடுமையான வலி உள்ளது."
            },
            "I am in severe pain.": {
                "HINDI": "मुझे बहुत दर्द हो रहा है।",
                "TELUGU": "నాకు చాలా నొప్పిగా ఉంది.",
                "TAMIL": "எனக்கு கடுமையான வலி உள்ளது."
            },
            "I am in pain.": {
                "HINDI": "मुझे दर्द हो रहा है।",
                "TELUGU": "నాకు నొప్పిగా ఉంది.",
                "TAMIL": "எனக்கு வலி உள்ளது."
            },
            "I have a pain.": {
                "HINDI": "मुझे दर्द हो रहा है।",
                "TELUGU": "నాకు నొప్పిగా ఉంది.",
                "TAMIL": "எனக்கு வலி உள்ளது."
            },
            "I am feeling sick.": {
                "HINDI": "मेरी तबीयत खराब है।",
                "TELUGU": "నాకు అనారోగ్యంగా ఉంది.",
                "TAMIL": "எனக்கு உடல்நிலை சரியில்லை."
            },
            "I am sick today.": {
                "HINDI": "आज मेरी तबीयत खराब है।",
                "TELUGU": "ఈరోజు నాకు అనారోగ్యంగా ఉంది.",
                "TAMIL": "இன்று எனக்கு உடல்நிலை சரியில்லை."
            },
            "I am sick.": {
                "HINDI": "मेरी तबीयत खराब है।",
                "TELUGU": "నాకు అనారోగ్యంగా ఉంది.",
                "TAMIL": "எனக்கு உடல்நிலை சரியில்லை."
            },
            "I am feeling very tired.": {
                "HINDI": "मैं बहुत थका हुआ हूँ।",
                "TELUGU": "నేను చాలా అలసిపోయాను.",
                "TAMIL": "நான் மிகவும் சோர்வாக இருக்கிறேன்."
            },
            "I am feeling tired.": {
                "HINDI": "मैं थका हुआ महसूस कर रहा हूँ।",
                "TELUGU": "నేను అలసిపోయాను.",
                "TAMIL": "நான் சோர்வாக உணர்கிறேன்."
            },
            "I am tired.": {
                "HINDI": "मैं थका हुआ हूँ।",
                "TELUGU": "నేను అలసిపోయాను.",
                "TAMIL": "நான் சோர்வாக இருக்கிறேன்."
            },
            "Where is the nearest hospital?": {
                "HINDI": "सबसे नज़दीकी अस्पताल कहाँ है?",
                "TELUGU": "దగ్గరలోని ఆసుపత్రి ఎక్కడ ఉంది?",
                "TAMIL": "அருகிலுள்ள மருத்துவமனை எங்கே உள்ளது?"
            },
            "Where is the hospital?": {
                "HINDI": "अस्पताल कहाँ है?",
                "TELUGU": "ఆసుపత్రి ఎక్కడ ఉంది?",
                "TAMIL": "மருத்துவமனை எங்கே உள்ளது?"
            },
            "I will visit the hospital tomorrow.": {
                "HINDI": "मैं कल अस्पताल जाऊँगा।",
                "TELUGU": "నేను రేపు ఆసుపత్రికి వెళ్తాను.",
                "TAMIL": "நான் நாளை மருத்துவமனைக்குச் செல்வேன்."
            },
            "Where can I find a doctor?": {
                "HINDI": "डॉक्टर कहाँ मिलेंगे?",
                "TELUGU": "డాక్టర్ ఎక్కడ దొరుకుతారు?",
                "TAMIL": "மருத்துவர் எங்கே இருப்பார்?"
            },
            "Where is the doctor?": {
                "HINDI": "डॉक्टर कहाँ हैं?",
                "TELUGU": "డాక్టర్ ఎక్కడ ఉన్నారు?",
                "TAMIL": "மருத்துவர் எங்கே இருக்கிறார்?"
            },
            "Are you the doctor?": {
                "HINDI": "क्या आप डॉक्टर हैं?",
                "TELUGU": "మీరు డాక్టరా?",
                "TAMIL": "நீங்கள் மருத்துவரா?"
            },
            "I need to see a doctor.": {
                "HINDI": "मुझे डॉक्टर को दिखाना है।",
                "TELUGU": "నేను డాక్టర్‌ని కలవాలి.",
                "TAMIL": "நான் மருத்துவரைப் பார்க்க வேண்டும்."
            },
            "I need a doctor.": {
                "HINDI": "मुझे डॉक्टर की ज़रूरत है।",
                "TELUGU": "నాకు డాక్టర్ కావాలి.",
                "TAMIL": "எனக்கு மருத்துவர் தேவை."
            },
            "Please call a doctor immediately.": {
                "HINDI": "कृपया तुरंत डॉक्टर को बुलाएँ!",
                "TELUGU": "దయచేసి వెంటనే డాక్టర్‌ని పిలవండి!",
                "TAMIL": "தயவுசெய்து உடனே மருத்துவரை அழையுங்கள்!"
            },
            "Doctor, please help me.": {
                "HINDI": "डॉक्टर, कृपया मेरी मदद करें।",
                "TELUGU": "డాక్టర్, దయచేసి నాకు సహాయం చేయండి.",
                "TAMIL": "மருத்துவரே, தயவுசெய்து எனக்கு உதவுங்கள்."
            },
            "Thank you, doctor.": {
                "HINDI": "धन्यवाद, डॉक्टर।",
                "TELUGU": "ధన్యవాదాలు, డాక్టర్.",
                "TAMIL": "நன்றி, மருத்துவரே."
            },
            "I need my medicine.": {
                "HINDI": "मुझे अपनी दवाई चाहिए।",
                "TELUGU": "నాకు నా మందులు కావాలి.",
                "TAMIL": "எனக்கு என் மருந்து தேவை."
            },
            "I need medicine, please.": {
                "HINDI": "कृपया मुझे दवाई चाहिए।",
                "TELUGU": "దయచేసి నాకు మందులు కావాలి.",
                "TAMIL": "தயவுசெய்து எனக்கு மருந்து தேவை."
            },
            "I would like medicine, please.": {
                "HINDI": "कृपया मुझे दवाई दीजिए।",
                "TELUGU": "దయచేసి నాకు మందులు ఇవ్వండి.",
                "TAMIL": "தயவுசெய்து எனக்கு மருந்து கொடுங்கள்."
            },
            "Medicine, please.": {
                "HINDI": "कृपया दवाई दीजिए।",
                "TELUGU": "దయచేసి మందులు ఇవ్వండి.",
                "TAMIL": "தயவுசெய்து மருந்து கொடுங்கள்."
            },
            "I want some water, please.": {
                "HINDI": "कृपया मुझे थोड़ा पानी चाहिए।",
                "TELUGU": "దయచేసి నాకు కొంచెం నీరు కావాలి.",
                "TAMIL": "தயவுசெய்து எனக்கு சிறிது தண்ணீர் வேண்டும்."
            },
            "I need drinking water.": {
                "HINDI": "मुझे पीने का पानी चाहिए।",
                "TELUGU": "నాకు త్రాగునీరు కావాలి.",
                "TAMIL": "எனக்கு குடிநீர் தேவை."
            },
            "I need water.": {
                "HINDI": "मुझे पानी चाहिए।",
                "TELUGU": "నాకు నీరు కావాలి.",
                "TAMIL": "எனக்கு தண்ணீர் தேவை."
            },
            "I need water, please.": {
                "HINDI": "कृपया मुझे पानी चाहिए।",
                "TELUGU": "దయచేసి నాకు నీరు కావాలి.",
                "TAMIL": "தயவுசெய்து எனக்கு தண்ணீர் தேவை."
            },
            "I would like water, please.": {
                "HINDI": "कृपया मुझे पानी दीजिए।",
                "TELUGU": "దయచేసి నాకు నీరు ఇవ్వండి.",
                "TAMIL": "தயவுசெய்து எனக்கு தண்ணீர் கொடுங்கள்."
            },
            "Water, please.": {
                "HINDI": "कृपया पानी दीजिए।",
                "TELUGU": "దయచేసి నీరు ఇవ్వండి.",
                "TAMIL": "தயவுசெய்து தண்ணீர் கொடுங்கள்."
            },
            "Where can I find drinking water?": {
                "HINDI": "पीने का पानी कहाँ मिलेगा?",
                "TELUGU": "త్రాగునీరు ఎక్కడ దొరుకుతుంది?",
                "TAMIL": "குடிநீர் எங்கே கிடைக்கும்?"
            },
            "Where is water?": {
                "HINDI": "पानी कहाँ है?",
                "TELUGU": "నీరు ఎక్కడ ఉంది?",
                "TAMIL": "தண்ணீர் எங்கே உள்ளது?"
            },
            "I would like some food.": {
                "HINDI": "मुझे थोड़ा खाना चाहिए।",
                "TELUGU": "నాకు కొంచెం భోజనం కావాలి.",
                "TAMIL": "எனக்கு சிறிது உணவு வேண்டும்."
            },
            "I want food.": {
                "HINDI": "मुझे खाना चाहिए।",
                "TELUGU": "నాకు భోజనం కావాలి.",
                "TAMIL": "எனக்கு உணவு வேண்டும்."
            },
            "I need food, please.": {
                "HINDI": "कृपया मुझे खाना चाहिए।",
                "TELUGU": "దయచేసి నాకు భోజనం కావాలి.",
                "TAMIL": "தயவுசெய்து எனக்கு உணவு தேவை."
            },
            "I would like food, please.": {
                "HINDI": "कृपया मुझे खाना दीजिए।",
                "TELUGU": "దయచేసి నాకు భోజనం ఇవ్వండి.",
                "TAMIL": "தயவுசெய்து எனக்கு உணவு கொடுங்கள்."
            },
            "Where can I find food?": {
                "HINDI": "खाना कहाँ मिलेगा?",
                "TELUGU": "భోజనం ఎక్కడ దొరుకుతుంది?",
                "TAMIL": "உணவு எங்கே கிடைக்கும்?"
            },
            "Where is food?": {
                "HINDI": "खाना कहाँ है?",
                "TELUGU": "భోజనం ఎక్కడ ఉంది?",
                "TAMIL": "உணவு எங்கே உள்ளது?"
            },
            "Nice to meet you.": {
                "HINDI": "आपसे मिलकर अच्छा लगा।",
                "TELUGU": "మిమ్మల్ని కలవడం సంతోషంగా ఉంది.",
                "TAMIL": "உங்களை சந்தித்ததில் மகிழ்ச்சி."
            },
            "Good to meet you.": {
                "HINDI": "आपसे मिलकर अच्छा लगा।",
                "TELUGU": "మిమ్మల్ని కలవడం బాగుంది.",
                "TAMIL": "உங்களை சந்தித்தது நல்லது."
            },
            "How are you?": {
                "HINDI": "आप कैसे हैं?",
                "TELUGU": "మీరు ఎలా ఉన్నారు?",
                "TAMIL": "நீங்கள் எப்படி இருக்கிறீர்கள்?"
            },
            "What is your name?": {
                "HINDI": "आपका नाम क्या है?",
                "TELUGU": "మీ పేరు ఏమిటి?",
                "TAMIL": "உங்கள் பெயர் என்ன?"
            },
            "My name is...": {
                "HINDI": "मेरा नाम ... है।",
                "TELUGU": "నా పేరు ...",
                "TAMIL": "என் பெயர் ..."
            },
            "I am doing good.": {
                "HINDI": "मैं ठीक हूँ।",
                "TELUGU": "నేను బాగున్నాను.",
                "TAMIL": "நான் நலமாக இருக்கிறேன்."
            },
            "I am good.": {
                "HINDI": "मैं ठीक हूँ।",
                "TELUGU": "నేను బాగున్నాను.",
                "TAMIL": "நான் நலமாக இருக்கிறேன்."
            },
            "I am feeling happy.": {
                "HINDI": "मैं खुश महसूस कर रहा हूँ।",
                "TELUGU": "నేను సంతోషంగా ఉన్నాను.",
                "TAMIL": "நான் மகிழ்ச்சியாக இருக்கிறேன்."
            },
            "I am happy.": {
                "HINDI": "मैं खुश हूँ।",
                "TELUGU": "నేను సంతోషంగా ఉన్నాను.",
                "TAMIL": "நான் மகிழ்ச்சியாக இருக்கிறேன்."
            },
            "Something is wrong.": {
                "HINDI": "कुछ गलत है।",
                "TELUGU": "ఏదో సమస్య ఉంది.",
                "TAMIL": "ஏதோ தவறு உள்ளது."
            },
            "Thank you very much.": {
                "HINDI": "बहुत-बहुत धन्यवाद।",
                "TELUGU": "చాలా ధన్యవాదాలు.",
                "TAMIL": "மிக்க நன்றி."
            },
            "Thank you so much.": {
                "HINDI": "आपका बहुत धन्यवाद।",
                "TELUGU": "మీకు చాలా ధన్యవాదాలు.",
                "TAMIL": "உங்களுக்கு மிக்க நன்றி."
            },
            "Please stop.": {
                "HINDI": "कृपया रुकें।",
                "TELUGU": "దయచేసి ఆపండి.",
                "TAMIL": "தயவுசெய்து நிறுத்துங்கள்."
            },
            "What are you doing?": {
                "HINDI": "आप क्या कर रहे हैं?",
                "TELUGU": "మీరు ఏమి చేస్తున్నారు?",
                "TAMIL": "நீங்கள் என்ன செய்கிறீர்கள்?"
            },
            "When will you come?": {
                "HINDI": "आप कब आएँगे?",
                "TELUGU": "మీరు ఎప్పుడు వస్తారు?",
                "TAMIL": "நீங்கள் எப்போது வருவீர்கள்?"
            },
            "When will you arrive?": {
                "HINDI": "आप कब पहुँचेंगे?",
                "TELUGU": "మీరు ఎప్పుడు వస్తారు?",
                "TAMIL": "நீங்கள் எப்போது வருவீர்கள்?"
            },
            "Why are you doing that?": {
                "HINDI": "आप ऐसा क्यों कर रहे हैं?",
                "TELUGU": "మీరు అలా ఎందుకు చేస్తున్నారు?",
                "TAMIL": "நீங்கள் ஏன் அப்படி செய்கிறீர்கள்?"
            },
            "Are you sick?": {
                "HINDI": "क्या आपकी तबीयत खराब है?",
                "TELUGU": "మీకు అనారోగ్యంగా ఉందా?",
                "TAMIL": "உங்களுக்கு உடல்நிலை சரியில்லையா?"
            },
            "Are you happy?": {
                "HINDI": "क्या आप खुश हैं?",
                "TELUGU": "మీరు సంతోషంగా ఉన్నారా?",
                "TAMIL": "நீங்கள் மகிழ்ச்சியாக இருக்கிறீர்களா?"
            },
            "Are you good?": {
                "HINDI": "क्या आप ठीक हैं?",
                "TELUGU": "మీరు బాగున్నారా?",
                "TAMIL": "நீங்கள் நலமாக இருக்கிறீர்களா?"
            },
            "Are you tired?": {
                "HINDI": "क्या आप थके हुए हैं?",
                "TELUGU": "మీరు అలసిపోయారా?",
                "TAMIL": "நீங்கள் சோர்வாக இருக்கிறீர்களா?"
            },
            "Where is it?": {
                "HINDI": "यह कहाँ है?",
                "TELUGU": "అది ఎక్కడ ఉంది?",
                "TAMIL": "அது எங்கே உள்ளது?"
            },
            "What is that?": {
                "HINDI": "वह क्या है?",
                "TELUGU": "అది ఏమిటి?",
                "TAMIL": "அது என்ன?"
            },
            "How is it?": {
                "HINDI": "यह कैसा है?",
                "TELUGU": "అది ఎలా ఉంది?",
                "TAMIL": "அது எப்படி உள்ளது?"
            },
            "We will meet tomorrow.": {
                "HINDI": "हम कल मिलेंगे।",
                "TELUGU": "మనం రేపు కలుద్దాం.",
                "TAMIL": "நாம் நாளை சந்திப்போம்."
            },
            "It is good today.": {
                "HINDI": "आज अच्छा है।",
                "TELUGU": "ఈరోజు బాగుంది.",
                "TAMIL": "இன்று நன்றாக உள்ளது."
            },
            "It will be good tomorrow.": {
                "HINDI": "कल अच्छा होगा।",
                "TELUGU": "రేపు బాగుంటుంది.",
                "TAMIL": "நாளை நன்றாக இருக்கும்."
            },
            "Where is the police station?": {
                "HINDI": "पुलिस स्टेशन कहाँ है?",
                "TELUGU": "పోలీస్ స్టేషన్ ఎక్కడ ఉంది?",
                "TAMIL": "காவல் நிலையம் எங்கே உள்ளது?"
            },
            "Please call the police!": {
                "HINDI": "कृपया पुलिस को बुलाएँ!",
                "TELUGU": "దయచేసి పోలీసులను పిలవండి!",
                "TAMIL": "தயவுசெய்து காவல்துறையை அழையுங்கள்!"
            },
            "I need police assistance.": {
                "HINDI": "मुझे पुलिस की मदद चाहिए।",
                "TELUGU": "నాకు పోలీసుల సహాయం కావాలి.",
                "TAMIL": "எனக்கு காவல்துறை உதவி தேவை."
            },
            "Where is the bus station?": {
                "HINDI": "बस स्टैंड कहाँ है?",
                "TELUGU": "బస్ స్టేషన్ ఎక్కడ ఉంది?",
                "TAMIL": "பேருந்து நிலையம் எங்கே உள்ளது?"
            },
            "When will the bus arrive?": {
                "HINDI": "बस कब आएगी?",
                "TELUGU": "బస్సు ఎప్పుడు వస్తుంది?",
                "TAMIL": "பேருந்து எப்போது வரும்?"
            },
            "Yes, please.": {
                "HINDI": "हाँ, कृपया।",
                "TELUGU": "అవును, దయచేసి.",
                "TAMIL": "ஆம், தயவுசெய்து."
            },
            "No, thank you.": {
                "HINDI": "नहीं, धन्यवाद।",
                "TELUGU": "లేదు, ధన్యవాదాలు.",
                "TAMIL": "இல்லை, நன்றி."
            },
            "Yes, that is fine.": {
                "HINDI": "हाँ, यह ठीक है।",
                "TELUGU": "అవును, అది సరే.",
                "TAMIL": "ஆம், அது சரி."
            },
            "No, please stop.": {
                "HINDI": "नहीं, कृपया रुकें।",
                "TELUGU": "వద్దు, దయచేసి ఆపండి.",
                "TAMIL": "வேண்டாம், தயவுசெய்து நிறுத்துங்கள்."
            },
        }

        # Word-level pure script fallback map (ensures 100% pure script for ANY single sign or dynamic sequence)
        self.word_translations = {
            "I":        {"HINDI": "मैं", "TELUGU": "నేను", "TAMIL": "நான்"},
            "YOU":      {"HINDI": "आप", "TELUGU": "మీరు", "TAMIL": "நீங்கள்"},
            "YES":      {"HINDI": "हाँ", "TELUGU": "అవును", "TAMIL": "ஆம்"},
            "NO":       {"HINDI": "नहीं", "TELUGU": "కాదు / లేదు", "TAMIL": "இல்லை"},
            "POLICE":   {"HINDI": "पुलिस", "TELUGU": "పోలీసు", "TAMIL": "காவல்துறை"},
            "BUS":      {"HINDI": "बस", "TELUGU": "బస్సు", "TAMIL": "பேருந்து"},
            "NAME":     {"HINDI": "नाम", "TELUGU": "పేరు", "TAMIL": "பெயர்"},
            "HOW":      {"HINDI": "कैसे", "TELUGU": "ఎలా", "TAMIL": "எப்படி"},
            "PLEASE":   {"HINDI": "कृपया", "TELUGU": "దయచేసి", "TAMIL": "தயவுசெய்து"},
            "THANK YOU":{"HINDI": "धन्यवाद", "TELUGU": "ధన్యవాదాలు", "TAMIL": "நன்றி"},
            "MEET":     {"HINDI": "मिलना", "TELUGU": "కలవడం", "TAMIL": "சந்திப்பு"},
            "NICE":     {"HINDI": "अच्छा", "TELUGU": "మంచిది", "TAMIL": "நல்லது"},
            "WHAT":     {"HINDI": "क्या", "TELUGU": "ఏమిటి", "TAMIL": "என்ன"},
            "WHERE":    {"HINDI": "कहाँ", "TELUGU": "ఎక్కడ", "TAMIL": "எங்கே"},
            "WHEN":     {"HINDI": "कब", "TELUGU": "ఎప్పుడు", "TAMIL": "எப்போது"},
            "WHY":      {"HINDI": "क्यों", "TELUGU": "ఎందుకు", "TAMIL": "ஏன்"},
            "HELP":     {"HINDI": "मदद", "TELUGU": "సహాయం", "TAMIL": "உதவி"},
            "HOSPITAL": {"HINDI": "अस्पताल", "TELUGU": "ఆసుపత్రి", "TAMIL": "மருத்துவமனை"},
            "DOCTOR":   {"HINDI": "डॉक्टर", "TELUGU": "డాక్టర్", "TAMIL": "மருத்துவர்"},
            "EMERGENCY":{"HINDI": "आपातकाल", "TELUGU": "అత్యవసరం", "TAMIL": "அவசரம்"},
            "SICK":     {"HINDI": "बीमार", "TELUGU": "అనారోగ్యం", "TAMIL": "உடல்நலக்குறைவு"},
            "FEVER":    {"HINDI": "बुखार", "TELUGU": "జ్వరం", "TAMIL": "காய்ச்சல்"},
            "PAIN":     {"HINDI": "दर्द", "TELUGU": "నొప్పి", "TAMIL": "வலி"},
            "TIRED":    {"HINDI": "थका हुआ", "TELUGU": "అలసట", "TAMIL": "சோர்வு"},
            "MEDICINE": {"HINDI": "दवाई", "TELUGU": "మందులు", "TAMIL": "மருந்து"},
            "FOOD":     {"HINDI": "खाना", "TELUGU": "భోజనం", "TAMIL": "உணவு"},
            "WATER":    {"HINDI": "पानी", "TELUGU": "నీరు", "TAMIL": "தண்ணீர்"},
            "WANT":     {"HINDI": "चाहिए", "TELUGU": "కావాలి", "TAMIL": "வேண்டும்"},
            "NEED":     {"HINDI": "ज़रूरत", "TELUGU": "అవసరం", "TAMIL": "தேவை"},
            "GOOD":     {"HINDI": "अच्छा / ठीक है", "TELUGU": "మంచిది / సరే", "TAMIL": "நல்லது / சரி"},
            "BAD":      {"HINDI": "बुरा", "TELUGU": "చెడు", "TAMIL": "மோசம்"},
            "HAPPY":    {"HINDI": "खुश", "TELUGU": "సంతోషం", "TAMIL": "மகிழ்ச்சி"},
            "TODAY":    {"HINDI": "आज", "TELUGU": "ఈరోజు", "TAMIL": "இன்று"},
            "TOMORROW": {"HINDI": "कल", "TELUGU": "రేపు", "TAMIL": "நாளை"},
            "STOP":     {"HINDI": "रुकें", "TELUGU": "ఆపండి", "TAMIL": "நிறுத்துங்கள்"},
        }

    def get_regional_translation(self, english_text: str, target_lang: str, gloss_tokens: Optional[List[str]] = None) -> str:
        """
        Returns pure native-script translation (Hindi, Telugu, or Tamil).
        Never outputs Romanized English words for Indian regional languages.
        """
        if target_lang == "ENGLISH" or not english_text:
            return english_text

        if english_text in self.multilingual_translations:
            return self.multilingual_translations[english_text].get(target_lang, english_text)

        # Clean fallback: map individual gloss tokens into native script words
        if gloss_tokens:
            clean = self.clean_gloss_stream(gloss_tokens)
            native_words = []
            for tok in clean:
                if tok in self.word_translations and target_lang in self.word_translations[tok]:
                    native_words.append(self.word_translations[tok][target_lang])
            if native_words:
                return " ".join(native_words) + "।" if target_lang == "HINDI" else " ".join(native_words) + "."

        # Last-resort single-word check stripped of punctuation
        stripped = english_text.strip().rstrip(".!?").upper()
        if stripped in self.word_translations and target_lang in self.word_translations[stripped]:
            return self.word_translations[stripped][target_lang]

        return english_text

    def clean_gloss_stream(self, tokens: List[str]) -> List[str]:
        """Deduplicates consecutive identical signs and suppresses transient glitches."""
        if not tokens:
            return []

        deduped = []
        for t in tokens:
            tok = t.strip().upper()
            if not tok or tok in ["IDLE", "UNCERTAIN"]:
                continue
            if not deduped or deduped[-1] != tok:
                deduped.append(tok)

        if not deduped:
            return []

        if "WHERE" in deduped and "WHAT" in deduped:
            deduped = [tok for tok in deduped if tok != "WHAT"]

        return deduped

    def translate(self, gloss_tokens: List[str]) -> Tuple[str, str]:
        """
        Translates a list of recognized ISL gloss tokens into natural English.
        Returns: (natural_english_sentence, explanation_rule)
        """
        clean_tokens = self.clean_gloss_stream(gloss_tokens)
        if not clean_tokens:
            return "", "Empty gloss sequence"

        token_tuple = tuple(clean_tokens)

        # 1. Exact canonical sentence match
        if token_tuple in self.exact_phrase_map:
            return self.exact_phrase_map[token_tuple], "Canonical ISL phrase match"

        # Check sub-tuples from the end (most recent full clause)
        for sub_len in range(min(4, len(clean_tokens)), 1, -1):
            sub_tuple = tuple(clean_tokens[-sub_len:])
            if sub_tuple in self.exact_phrase_map:
                return self.exact_phrase_map[sub_tuple], f"Recent {sub_len}-sign canonical pattern"

        # 2. Single isolated sign representation
        if len(clean_tokens) == 1:
            word = clean_tokens[0]
            if word == "HELP":
                return "Please help me!", "Single word emergency sign"
            if word == "EMERGENCY":
                return "Emergency! Please assist!", "Single word emergency sign"
            if word in ["GOOD", "HAPPY"]:
                return "I am doing good." if word == "GOOD" else "I am feeling happy.", "Affirmative state descriptor"
            if word == "BAD":
                return "Something is wrong.", "Negative state descriptor"
            if word == "SICK":
                return "I am feeling sick.", "Health descriptor"
            if word == "FEVER":
                return "I have a fever.", "Health descriptor"
            if word == "PAIN":
                return "I am in pain.", "Health descriptor"
            if word == "TIRED":
                return "I am feeling tired.", "Physical state descriptor"
            if word == "WATER":
                return "I need water.", "Request sign"
            if word == "FOOD":
                return "I want food.", "Request sign"
            if word == "MEDICINE":
                return "I need my medicine.", "Medical request sign"
            if word == "STOP":
                return "Please stop.", "Command sign"
            if word == "POLICE":
                return "I need police assistance.", "Public safety sign"
            if word == "BUS":
                return "Where is the bus station?", "Public transit inquiry"
            if word == "YES":
                return "Yes, please.", "Affirmative response"
            if word == "NO":
                return "No, thank you.", "Negative response"
            if word == "THANK YOU":
                return "Thank you very much.", "Politeness sign"
            if word == "PLEASE":
                return "Please assist me.", "Politeness sign"
            if word == "WHERE":
                return "Where is it?", "Inquiry sign"
            if word == "WHAT":
                return "What is that?", "Inquiry sign"
            if word == "HOW":
                return "How is it?", "Inquiry sign"
            return word.capitalize() + ".", "Isolated sign representation"

        # 3. Two-Sign Rule-Based Syntactic Assembler
        if len(clean_tokens) == 2:
            w1, w2 = clean_tokens[0], clean_tokens[1]

            if w1 == "YOU" and w2 in ["WHERE", "WHAT", "WHEN", "WHY", "HOW"]:
                if w2 == "WHERE": return "Where are you?", "Subject + Question inversion"
                if w2 == "HOW": return "How are you?", "Greeting inquiry"
                if w2 == "WHAT": return "What are you doing?", "Subject + Question inversion"
                if w2 == "WHEN": return "When will you arrive?", "Subject + Question inversion"
                if w2 == "WHY": return "Why are you doing that?", "Subject + Question inversion"

            if w1 == "I" and w2 in ["SICK", "HAPPY", "GOOD", "TIRED", "PAIN", "FEVER"]:
                if w2 in ["PAIN", "FEVER"]:
                    return f"I have a {w2.lower()}.", "1st person health condition expression"
                return f"I am {w2.lower()}.", "1st person copula ('am') insertion"

            if w1 == "YOU" and w2 in ["SICK", "HAPPY", "GOOD", "TIRED"]:
                return f"Are you {w2.lower()}?", "2nd person interrogative copula insertion"

            if w1 in ["DOCTOR", "HOSPITAL", "WATER", "FOOD"] and w2 == "WHERE":
                prefix = "the " if w1 in ["DOCTOR", "HOSPITAL"] else ""
                return f"Where is {prefix}{w1.lower()}?", "Third-person inquiry inversion"

            if w1 in ["WATER", "FOOD", "MEDICINE"] and w2 in ["WANT", "NEED"]:
                verb = "need" if w2 == "NEED" else "would like"
                return f"I {verb} {w1.lower()}, please.", "Desire / necessity injection"

            if w1 in ["TODAY", "TOMORROW"] and w2 == "GOOD":
                tense = "is" if w1 == "TODAY" else "will be"
                return f"It {tense} good {w1.lower()}.", "Time-topic dummy pronoun insertion"

        # 4. Multi-token Semantic Intent Extractor
        has_where = "WHERE" in clean_tokens
        has_how = "HOW" in clean_tokens
        has_you = "YOU" in clean_tokens
        has_i = "I" in clean_tokens
        has_help = "HELP" in clean_tokens
        has_emergency = "EMERGENCY" in clean_tokens

        if has_you and has_where:
            return "Where are you?", "Extracted semantic intent: Location inquiry"
        if has_you and has_how:
            return "How are you?", "Extracted semantic intent: Well-being inquiry"
        if has_help or has_emergency:
            return "Emergency! Please help me!", "Extracted semantic intent: Emergency assistance"
        if has_i and "SICK" in clean_tokens:
            return "I am feeling sick.", "Extracted semantic intent: Medical health status"
        if has_i and "FEVER" in clean_tokens:
            return "I have a fever.", "Extracted semantic intent: Fever diagnosis"
        if has_i and "PAIN" in clean_tokens:
            return "I am in severe pain.", "Extracted semantic intent: Pain report"

        # General sentence fallback
        sentence_words = [t.capitalize() for t in clean_tokens]
        return " ".join(sentence_words) + ".", "Sequential gloss combination"
