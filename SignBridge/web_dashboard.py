"""
SignBridge - Bidirectional Indian Sign Language Communication App (v4.0)
Clean, human-centered white interface designed for real-world public spaces
(Hospitals, Police Stations, Railway Counters) & interactive ISL learning.

Modes:
1. Translator Mode (Two-Way Conversation):
   - Deaf Signer -> Hearing Person: Live webcam sign detection, English & pure native script
     (Hindi, Telugu, Tamil) sentence synthesis + spoken voice output.
   - Hearing Person -> Deaf Signer:
     (a) Search & Reply in Sign Language: Type any reply (e.g. "okay", "wait", "water",
         "medicine", "doctor") to see how to sign it with step-by-step posture guidance
         and live camera verification.
     (b) Voice Reply (Speech-to-Text): Speak into the mic to show large readable captions.
2. Learn ISL Game Mode:
   - Fun interactive practice game with random sign challenges and +10 score points.
"""

import os
import sys
import time
import threading
import cv2
import webbrowser
from flask import Flask, Response, jsonify, request, send_file, render_template_string

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from SignBridge.live_dashboard import SignBridgeDashboard

app = Flask(__name__)

dashboard = None
camera_lock = threading.Lock()
frame_cond = threading.Condition(camera_lock)
current_frame_bytes = None
frame_seq_id = 0
is_running = True


def camera_stream_worker():
    global current_frame_bytes, frame_seq_id, is_running, dashboard
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[SignBridge Web] Error: Camera 0 could not be opened.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    latest_raw = {"frame": None, "seq": 0}
    raw_cond = threading.Condition()

    def _grab_loop():
        while is_running and cap.isOpened():
            ret, frm = cap.read()
            if ret:
                with raw_cond:
                    latest_raw["frame"] = frm
                    latest_raw["seq"] += 1
                    raw_cond.notify()
            else:
                time.sleep(0.01)

    threading.Thread(target=_grab_loop, daemon=True).start()
    print("[SignBridge Web] Clean white-theme communication app initialized.")
    last_grabbed_seq = 0

    while is_running and cap.isOpened():
        with raw_cond:
            if latest_raw["seq"] == last_grabbed_seq:
                raw_cond.wait(timeout=0.1)
            if latest_raw["seq"] == last_grabbed_seq or latest_raw["frame"] is None:
                continue
            frame = latest_raw["frame"]
            last_grabbed_seq = latest_raw["seq"]

        frame = cv2.flip(frame, 1)
        annotated = dashboard.process_frame(frame, render_opencv_hud=False)

        if annotated.shape[1] > 960:
            annotated = cv2.resize(annotated, (960, 540), interpolation=cv2.INTER_AREA)

        ret, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ret:
            with frame_cond:
                current_frame_bytes = buffer.tobytes()
                frame_seq_id += 1
                frame_cond.notify_all()

    cap.release()
    print("[SignBridge Web] Camera stream closed.")


def generate_mjpeg():
    global current_frame_bytes, frame_seq_id
    last_id = -1
    while is_running:
        with frame_cond:
            if frame_seq_id == last_id:
                frame_cond.wait(timeout=0.1)
            if frame_seq_id == last_id or current_frame_bytes is None:
                continue
            frame_data = current_frame_bytes
            last_id = frame_seq_id
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SignBridge — Two-Way Sign Language Communicator</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Devanagari:wght@500;700&family=Noto+Sans+Telugu:wght@500;700&family=Noto+Sans+Tamil:wght@500;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

    <style>
        :root {
            --bg-page: #F9FAFB;
            --bg-white: #FFFFFF;
            --bg-subtle: #F3F4F6;
            --border: #E5E7EB;
            --border-strong: #D1D5DB;

            --text-dark: #111827;
            --text-body: #374151;
            --text-muted: #6B7280;

            --teal: #0F766E;
            --teal-soft: #F0FDFA;
            --teal-border: #99F6E4;

            --blue: #1D4ED8;
            --blue-soft: #EFF6FF;
            --blue-border: #BFDBFE;

            --green: #15803D;
            --green-soft: #F0FDF4;
            --green-border: #BBF7D0;

            --purple: #6D28D9;
            --purple-soft: #F5F3FF;
            --purple-border: #DDD6FE;

            --red: #DC2626;
            --shadow: 0 1px 3px rgba(0, 0, 0, 0.06), 0 1px 2px rgba(0, 0, 0, 0.04);
            --shadow-md: 0 4px 14px rgba(0, 0, 0, 0.06);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: var(--bg-page);
            color: var(--text-dark);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            -webkit-font-smoothing: antialiased;
        }

        /* ================= CLEAN WHITE HEADER ================= */
        header {
            background: var(--bg-white);
            border-bottom: 1px solid var(--border);
            padding: 14px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
            position: sticky;
            top: 0;
            z-index: 40;
        }

        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .brand-logo {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background: var(--teal);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 19px;
        }

        .brand-name {
            font-size: 19px;
            font-weight: 800;
            color: var(--text-dark);
            letter-spacing: -0.3px;
        }

        .brand-desc {
            font-size: 12px;
            color: var(--text-muted);
        }

        /* Segmented Mode Switcher */
        .mode-tabs {
            display: inline-flex;
            background: var(--bg-subtle);
            padding: 4px;
            border-radius: 10px;
            border: 1px solid var(--border);
            gap: 4px;
        }

        .mode-tab {
            border: none;
            background: transparent;
            padding: 7px 14px;
            border-radius: 7px;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 7px;
            transition: all 0.15s ease;
        }

        .mode-tab.active {
            background: var(--bg-white);
            color: var(--text-dark);
            box-shadow: var(--shadow);
        }

        .mode-tab.active.game-tab {
            color: var(--purple);
        }

        .header-right {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }

        .clean-btn {
            background: var(--bg-white);
            border: 1px solid var(--border);
            color: var(--text-body);
            padding: 7px 13px;
            border-radius: 8px;
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            transition: all 0.15s ease;
        }

        .clean-btn:hover {
            border-color: var(--border-strong);
            background: var(--bg-subtle);
        }

        .fps-pill {
            background: var(--green-soft);
            border: 1px solid var(--green-border);
            color: var(--green);
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #16A34A;
        }

        /* ================= MAIN TWO-COLUMN LAYOUT ================= */
        main {
            max-width: 1460px;
            width: 100%;
            margin: 0 auto;
            padding: 22px 28px;
            display: grid;
            grid-template-columns: 1.12fr 0.88fr;
            gap: 24px;
            flex: 1;
        }

        @media (max-width: 1100px) {
            main { grid-template-columns: 1fr; }
        }

        .white-card {
            background: var(--bg-white);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 22px;
            box-shadow: var(--shadow);
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .section-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }

        .section-head-left {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .icon-circle {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 15px;
        }

        .icon-teal { background: var(--teal-soft); color: var(--teal); border: 1px solid var(--teal-border); }
        .icon-blue { background: var(--blue-soft); color: var(--blue); border: 1px solid var(--blue-border); }

        .section-title {
            font-size: 15px;
            font-weight: 700;
            color: var(--text-dark);
        }

        .section-sub {
            font-size: 12px;
            color: var(--text-muted);
        }

        /* ================= CAMERA VIEWPORT ================= */
        .camera-box {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            background: #111827;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border);
        }

        .camera-box img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .cam-badge-top {
            position: absolute;
            top: 12px;
            left: 12px;
            right: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            pointer-events: none;
        }

        .cam-sign-pill {
            background: rgba(255, 255, 255, 0.94);
            color: var(--text-dark);
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 700;
            box-shadow: var(--shadow-md);
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }

        .cam-sign-pill span {
            color: var(--teal);
            font-weight: 800;
            font-size: 15px;
        }

        .cam-conf-pill {
            background: rgba(17, 24, 39, 0.78);
            color: #FFFFFF;
            padding: 5px 11px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
        }

        /* Clean Progress Meter */
        .hold-row {
            display: flex;
            align-items: center;
            gap: 12px;
            background: var(--bg-subtle);
            padding: 10px 14px;
            border-radius: 10px;
            border: 1px solid var(--border);
        }

        .hold-label {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-body);
            white-space: nowrap;
        }

        .hold-track {
            flex: 1;
            height: 8px;
            background: #E5E7EB;
            border-radius: 999px;
            overflow: hidden;
        }

        .hold-fill {
            height: 100%;
            width: 0%;
            background: var(--teal);
            border-radius: 999px;
            transition: width 0.08s linear;
        }

        .hold-pct {
            font-size: 12px;
            font-weight: 700;
            color: var(--teal);
            width: 38px;
            text-align: right;
        }

        /* Gloss Sequence Bar */
        .gloss-box {
            background: var(--bg-white);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px 14px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .gloss-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 11.5px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.4px;
        }

        .gloss-list {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 7px;
            min-height: 34px;
        }

        .gloss-chip {
            background: var(--teal-soft);
            color: var(--teal);
            border: 1px solid var(--teal-border);
            padding: 4px 11px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: 700;
        }

        /* ================= TRANSLATION OUTPUT CARD ================= */
        .translation-card {
            background: var(--teal-soft);
            border: 1px solid var(--teal-border);
            border-radius: 14px;
            padding: 18px 20px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .translation-eyebrow {
            font-size: 11px;
            font-weight: 700;
            color: var(--teal);
            text-transform: uppercase;
            letter-spacing: 0.6px;
        }

        .english-output {
            font-size: 24px;
            font-weight: 800;
            color: var(--text-dark);
            line-height: 1.3;
        }

        .regional-output {
            font-size: 24px;
            font-weight: 700;
            color: var(--teal);
            line-height: 1.45;
            font-family: 'Noto Sans Telugu', 'Noto Sans Devanagari', 'Noto Sans Tamil', 'Inter', sans-serif;
        }

        .lang-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 4px;
        }

        .lang-tabs {
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
        }

        .lang-btn {
            background: var(--bg-white);
            border: 1px solid var(--border);
            color: var(--text-body);
            padding: 6px 13px;
            border-radius: 7px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
        }

        .lang-btn.active {
            background: var(--teal);
            color: #FFFFFF;
            border-color: var(--teal);
        }

        .speak-primary-btn {
            background: var(--teal);
            color: #FFFFFF;
            border: none;
            padding: 8px 16px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }

        .speak-primary-btn:hover { opacity: 0.92; }

        /* ================= RIGHT SIDE: HEARING PERSON REPLY ================= */
        .reply-search-panel {
            background: var(--blue-soft);
            border: 1px solid var(--blue-border);
            border-radius: 14px;
            padding: 16px 18px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .panel-label {
            font-size: 12px;
            font-weight: 700;
            color: var(--blue);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .search-input-wrap {
            position: relative;
            display: flex;
            align-items: center;
        }

        .search-input-wrap i {
            position: absolute;
            left: 13px;
            color: var(--text-muted);
            font-size: 14px;
        }

        .reply-search-input {
            width: 100%;
            padding: 11px 38px 11px 38px;
            border-radius: 10px;
            border: 1px solid var(--blue-border);
            background: var(--bg-white);
            font-size: 14px;
            font-family: inherit;
            color: var(--text-dark);
            outline: none;
        }

        .reply-search-input:focus {
            border-color: var(--blue);
            box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12);
        }

        .clear-search-x {
            position: absolute;
            right: 10px;
            border: none;
            background: transparent;
            color: var(--text-muted);
            cursor: pointer;
            padding: 4px 6px;
            display: none;
        }

        .quick-reply-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }

        .quick-chip {
            background: var(--bg-white);
            border: 1px solid var(--blue-border);
            color: var(--blue);
            padding: 5px 11px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }

        .quick-chip:hover, .quick-chip.selected {
            background: var(--blue);
            color: #FFFFFF;
            border-color: var(--blue);
        }

        /* Guided Sign Reply Viewer Box */
        .guided-reply-card {
            background: var(--bg-white);
            border: 2px solid var(--blue);
            border-radius: 12px;
            padding: 14px 16px;
            display: none;
            flex-direction: column;
            gap: 10px;
            box-shadow: var(--shadow-md);
        }

        .guided-reply-card.active {
            display: flex;
        }

        .guided-reply-card.verified {
            border-color: #16A34A;
            background: var(--green-soft);
        }

        .guide-top-row {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 12px;
        }

        .guide-visual-wrap {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .guide-svg-box {
            width: 78px;
            height: 78px;
            flex-shrink: 0;
            border-radius: 12px;
            background: var(--blue-soft);
            border: 1px solid var(--blue-border);
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .guide-sign-heading {
            font-size: 18px;
            font-weight: 800;
            color: var(--text-dark);
        }

        .guide-hand-pill {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 5px;
            background: var(--bg-subtle);
            color: var(--text-body);
            margin: 3px 0 5px 0;
        }

        .guide-steps {
            font-size: 13.5px;
            color: var(--text-body);
            line-height: 1.45;
        }

        .guide-footer-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding-top: 8px;
            border-top: 1px solid var(--border);
            flex-wrap: wrap;
        }

        .guide-status-text {
            font-size: 12px;
            font-weight: 600;
            color: var(--blue);
        }

        .guided-reply-card.verified .guide-status-text {
            color: var(--green);
        }

        /* Voice Reply Card */
        .voice-reply-card {
            background: var(--bg-subtle);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 15px 18px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .voice-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
        }

        .mic-btn {
            background: var(--text-dark);
            color: #FFFFFF;
            border: none;
            padding: 8px 15px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }

        .mic-btn.recording {
            background: var(--red);
            animation: micPulse 1.1s infinite;
        }

        @keyframes micPulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.72; }
        }

        .caption-display {
            background: var(--bg-white);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 14px;
            font-size: 16px;
            font-weight: 600;
            color: var(--text-dark);
            min-height: 48px;
            display: flex;
            align-items: center;
        }

        /* Learn / Game Mode Card */
        .game-mode-card {
            background: var(--purple-soft);
            border: 1px solid var(--purple-border);
            border-radius: 14px;
            padding: 16px 18px;
            display: none;
            flex-direction: column;
            gap: 8px;
        }

        .game-mode-card.active {
            display: flex;
        }

        .game-word {
            font-size: 22px;
            font-weight: 800;
            color: var(--purple);
        }

        /* Conversation Log */
        .chat-box {
            background: var(--bg-subtle);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px 14px;
            max-height: 170px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 8px;
            flex: 1;
        }

        .chat-item {
            background: var(--bg-white);
            border: 1px solid var(--border);
            border-radius: 9px;
            padding: 8px 12px;
            font-size: 13px;
            line-height: 1.4;
        }

        .chat-item strong {
            font-size: 11px;
            display: block;
            margin-bottom: 2px;
            text-transform: uppercase;
        }

        .chat-item.deaf strong { color: var(--teal); }
        .chat-item.staff strong { color: var(--blue); }

        .bottom-actions {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }

        /* Modal Dictionary */
        .modal-bg {
            position: fixed;
            inset: 0;
            background: rgba(17, 24, 39, 0.45);
            backdrop-filter: blur(3px);
            z-index: 80;
            display: none;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }

        .modal-card {
            background: var(--bg-white);
            border-radius: 16px;
            max-width: 820px;
            width: 100%;
            max-height: 84vh;
            display: flex;
            flex-direction: column;
            box-shadow: var(--shadow-md);
            border: 1px solid var(--border);
        }

        .modal-head {
            padding: 16px 22px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .modal-grid {
            padding: 18px 22px;
            overflow-y: auto;
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }

        .dict-item {
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 11px 14px;
            cursor: pointer;
            background: var(--bg-white);
        }

        .dict-item:hover {
            border-color: var(--blue);
            background: var(--blue-soft);
        }
    </style>
</head>
<body>

    <header>
        <div class="brand-wrap">
            <div class="brand-logo"><i class="fa-solid fa-hands-asl-interpreting"></i></div>
            <div>
                <div class="brand-name">SignBridge</div>
                <div class="brand-desc">Two-Way Sign Language Communicator · Hospitals & Public Desks</div>
            </div>
        </div>

        <div class="mode-tabs">
            <button class="mode-tab active" id="tabTranslate" onclick="switchMode('TRANSLATE')">
                <i class="fa-solid fa-comments"></i> Translator Mode (Two-Way)
            </button>
            <button class="mode-tab game-tab" id="tabGame" onclick="switchMode('TUTOR')">
                <i class="fa-solid fa-gamepad"></i> Learn ISL Game (+10 pts)
            </button>
        </div>

        <div class="header-right">
            <button class="clean-btn" onclick="toggleSkeleton()" id="skelBtn">
                <i class="fa-solid fa-bone"></i> <span id="skelText">Skeleton: ON</span>
            </button>
            <button class="clean-btn" onclick="toggleModel()" id="modelBtn">
                <i class="fa-solid fa-microchip"></i> <span id="modelText">Random Forest</span>
            </button>
            <div class="fps-pill">
                <span class="live-dot"></span>
                <span id="fpsText">20 FPS</span>
            </div>
        </div>
    </header>

    <main>
        <!-- ================= LEFT COLUMN: DEAF SIGNER -> TEXT & VOICE ================= -->
        <div class="white-card">
            <div class="section-head">
                <div class="section-head-left">
                    <div class="icon-circle icon-teal"><i class="fa-solid fa-hand"></i></div>
                    <div>
                        <div class="section-title">Deaf Signer Camera</div>
                        <div class="section-sub">Recognizes ISL gestures and speaks the translated sentence aloud</div>
                    </div>
                </div>
                <span class="clean-btn" style="cursor:default; background: var(--bg-subtle);" id="handsTag">Detecting hands...</span>
            </div>

            <div class="camera-box">
                <img src="/video_feed" alt="Live Camera Feed">
                <div class="cam-badge-top">
                    <div class="cam-sign-pill">
                        Active Sign: <span id="activeSignText">IDLE</span>
                    </div>
                    <div class="cam-conf-pill" id="confText">0% confidence</div>
                </div>
            </div>

            <div class="hold-row">
                <span class="hold-label">Hold sign steady (0.35s)</span>
                <div class="hold-track">
                    <div class="hold-fill" id="holdBar"></div>
                </div>
                <span class="hold-pct" id="holdPct">0%</span>
            </div>

            <div class="gloss-box">
                <div class="gloss-top">
                    <span>Detected Sign Words</span>
                    <div style="display:flex; gap:6px;">
                        <button class="clean-btn" style="padding:3px 9px; font-size:11.5px;" onclick="undoSign()">
                            <i class="fa-solid fa-rotate-left"></i> Undo
                        </button>
                        <button class="clean-btn" style="padding:3px 9px; font-size:11.5px;" onclick="clearSigns()">
                            <i class="fa-solid fa-trash"></i> Clear
                        </button>
                    </div>
                </div>
                <div class="gloss-list" id="glossList">
                    <span style="color:var(--text-muted); font-size:13px;">Ready — sign in front of the camera to build a sentence.</span>
                </div>
            </div>

            <div class="translation-card">
                <div class="translation-eyebrow">Translated Sentence (Deaf Person → Hearing Person)</div>
                <div class="english-output" id="englishSentence">"Ready. Begin signing..."</div>
                <div class="regional-output" id="regionalSentence" style="display:none;"></div>

                <div class="lang-bar">
                    <div class="lang-tabs">
                        <button class="lang-btn active" onclick="setLanguage('ENGLISH')" id="lang_ENGLISH">English</button>
                        <button class="lang-btn" onclick="setLanguage('HINDI')" id="lang_HINDI">हिन्दी</button>
                        <button class="lang-btn" onclick="setLanguage('TELUGU')" id="lang_TELUGU">తెలుగు</button>
                        <button class="lang-btn" onclick="setLanguage('TAMIL')" id="lang_TAMIL">தமிழ்</button>
                    </div>
                    <button class="speak-primary-btn" onclick="speakNow()">
                        <i class="fa-solid fa-volume-high"></i> Speak Aloud
                    </button>
                </div>
            </div>
        </div>

        <!-- ================= RIGHT COLUMN: HEARING PERSON REPLY & CONVERSATION ================= -->
        <div class="white-card">
            <div class="section-head">
                <div class="section-head-left">
                    <div class="icon-circle icon-blue"><i class="fa-solid fa-user-doctor"></i></div>
                    <div>
                        <div class="section-title">Hearing Person Reply</div>
                        <div class="section-sub">Reply back using Search-to-Sign Guide or Voice Captions</div>
                    </div>
                </div>
            </div>

            <!-- Learn ISL Game Card (Visible ONLY in Learn ISL Game Mode) -->
            <div class="game-mode-card" id="gameCard">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:800; text-transform:uppercase; color:var(--purple);">
                        <i class="fa-solid fa-trophy"></i> Learn ISL Fun Challenge
                    </span>
                    <span style="font-size:13px; font-weight:800; color:var(--green);" id="gameScore">Score: 0 pts</span>
                </div>
                <div class="game-word" id="gameTarget">SIGN: "HELP"</div>
                <div style="font-size:13.5px; color:var(--text-body);" id="gameInstr">Rest your RIGHT fist on top of flat LEFT palm.</div>
            </div>

            <!-- NEW: Search & Show Back in Sign Language (Translator Mode Bidirectional Reply) -->
            <div class="reply-search-panel" id="replySearchPanel">
                <div class="panel-label">
                    <span><i class="fa-solid fa-magnifying-glass"></i> Reply in Sign Language (Type a word to see how to sign it)</span>
                </div>

                <div class="search-input-wrap">
                    <i class="fa-solid fa-search"></i>
                    <input type="text" class="reply-search-input" id="replySearchInput"
                           placeholder="Type e.g. okay, wait, water, doctor, medicine, hospital..."
                           oninput="handleReplySearch(this.value)">
                    <button class="clear-search-x" id="clearSearchBtn" onclick="clearReplyGuide()">
                        <i class="fa-solid fa-xmark"></i>
                    </button>
                </div>

                <div class="quick-reply-chips" id="quickReplyChips">
                    <!-- Populated via JS -->
                </div>

                <!-- Selected Sign Visual Instruction Card -->
                <div class="guided-reply-card" id="guidedReplyCard">
                    <div class="guide-top-row">
                        <div class="guide-visual-wrap">
                            <div class="guide-svg-box" id="guideSvgBox"></div>
                            <div>
                                <div class="guide-sign-heading" id="guideSignTitle">OKAY (GOOD)</div>
                                <span class="guide-hand-pill" id="guideHandBadge">1-Hand Sign</span>
                                <div class="guide-steps" id="guideStepsText">Point your thumb straight up at chest level.</div>
                            </div>
                        </div>
                    </div>

                    <div class="guide-footer-row">
                        <span class="guide-status-text" id="guideVerifyStatus">
                            <i class="fa-solid fa-camera"></i> Optional: Try signing in camera to verify
                        </span>
                        <div style="display:flex; gap:6px;">
                            <button class="clean-btn" style="padding:5px 10px; font-size:12px;" onclick="markReplyShown()">
                                <i class="fa-solid fa-check"></i> Log Reply
                            </button>
                            <button class="clean-btn" style="padding:5px 10px; font-size:12px;" onclick="clearReplyGuide()">
                                Done
                            </button>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Option 2: Voice Reply (Microphone -> Subtitles for Deaf Person) -->
            <div class="voice-reply-card">
                <div class="voice-top">
                    <span style="font-size:12.5px; font-weight:700; color:var(--text-body);">
                        <i class="fa-solid fa-microphone"></i> Or Reply with Voice (Live Captions for Deaf User)
                    </span>
                    <button class="mic-btn" id="micBtn" onclick="startVoiceReply()">
                        <i class="fa-solid fa-microphone"></i> <span id="micBtnText">Press to Speak</span>
                    </button>
                </div>
                <div class="caption-display" id="hearingCaption">
                    "Press 'Press to Speak' and talk clearly to display captions..."
                </div>
            </div>

            <!-- Conversation History -->
            <div style="display:flex; flex-direction:column; gap:8px; flex:1;">
                <div class="gloss-top">
                    <span>Two-Way Conversation Log</span>
                    <span style="font-size:11px; color:var(--text-muted);">Live Transcript</span>
                </div>
                <div class="chat-box" id="chatHistory">
                    <div class="chat-item deaf">
                        <strong>System Ready</strong>
                        Deaf person can sign on the left. Hearing person can search any reply sign or speak on the right.
                    </div>
                </div>
            </div>

            <div class="bottom-actions">
                <button class="clean-btn" style="justify-content:center; padding:10px;" onclick="downloadLog()">
                    <i class="fa-solid fa-download"></i> Save Conversation Log
                </button>
                <button class="clean-btn" style="justify-content:center; padding:10px;" onclick="openDictionary()">
                    <i class="fa-solid fa-book-open"></i> Browse All 31 Signs
                </button>
            </div>
        </div>
    </main>

    <!-- All Signs Modal -->
    <div class="modal-bg" id="dictModal" onclick="if(event.target.id==='dictModal') closeDictionary()">
        <div class="modal-card">
            <div class="modal-head">
                <h3 style="font-size:17px; font-weight:800;">All 31 ISL Signs — Click Any Sign to Show Guide</h3>
                <button class="clean-btn" onclick="closeDictionary()"><i class="fa-solid fa-xmark"></i> Close</button>
            </div>
            <div class="modal-grid" id="dictGrid"></div>
        </div>
    </div>

    <script>
        // Full 31-Sign Guide with Synonyms/Aliases so normal users can search naturally (e.g. "okay", "wait", "tablet", "fine")
        const SIGN_LIBRARY = [
            { sign: "GOOD", title: "OKAY / GOOD", hands: "1-Hand", pose: "thumb_up", aliases: ["okay", "ok", "fine", "alright", "yes", "good", "well", "great"], desc: "Make a gentle fist with your right hand and point your THUMB straight UP at chest level." },
            { sign: "STOP", title: "WAIT / STOP", hands: "1-Hand", pose: "open_palm_up", aliases: ["wait", "stop", "hold on", "halt", "pause", "stay"], desc: "Hold your right palm open, flat, and upright facing outward toward the Deaf person." },
            { sign: "THANK YOU", title: "THANK YOU", hands: "1-Hand", pose: "chin_forward", aliases: ["thank", "thanks", "thank you", "grateful"], desc: "Touch your fingertips lightly to your chin and move your flat hand forward smoothly." },
            { sign: "PLEASE", title: "PLEASE", hands: "1-Hand", pose: "chest_palm", aliases: ["please", "kindly", "sorry", "excuse"], desc: "Place your open flat right palm in the center of your chest in a calm circular motion." },
            { sign: "WATER", title: "WATER", hands: "1-Hand", pose: "three_fingers", aliases: ["water", "drink", "thirsty", "paani"], desc: "Raise 3 middle fingers (index, middle, ring) like a 'W' near your chin/mouth." },
            { sign: "DOCTOR", title: "DOCTOR", hands: "2-Hand", pose: "wrist_pulse", aliases: ["doctor", "physician", "nurse", "checkup"], desc: "Hold your left palm up and tap two fingers of your right hand onto your left wrist (checking pulse)." },
            { sign: "MEDICINE", title: "MEDICINE / TABLET", hands: "2-Hand", pose: "palm_grind", aliases: ["medicine", "tablet", "pill", "pills", "drug", "syrup"], desc: "Hold your left palm flat and rub/press your right thumb or knuckles gently onto the center." },
            { sign: "HOSPITAL", title: "HOSPITAL / CLINIC", hands: "2-Hand", pose: "plus_cross", aliases: ["hospital", "clinic", "ward", "room", "emergency room"], desc: "Extend both index fingers and cross them together to form a '+' plus sign." },
            { sign: "HELP", title: "HELP", hands: "2-Hand", pose: "fist_on_palm", aliases: ["help", "assist", "support", "aid"], desc: "Hold your left hand open and flat, and rest your closed right fist firmly on top of it." },
            { sign: "TODAY", title: "TODAY / NOW", hands: "2-Hand", pose: "palms_down", aliases: ["today", "now", "right now", "currently"], desc: "Hold both open palms facing downward at chest level (or show 'Y' shape on both hands)." },
            { sign: "TOMORROW", title: "TOMORROW", hands: "1-Hand", pose: "cheek_thumb", aliases: ["tomorrow", "next day", "later"], desc: "Touch your right thumb lightly near your cheek and rotate your hand forward." },
            { sign: "YOU", title: "YOU", hands: "1-Hand", pose: "point_forward", aliases: ["you", "your"], desc: "Point your right index finger smoothly toward the person you are speaking with." },
            { sign: "I", title: "I / ME", hands: "1-Hand", pose: "point_self", aliases: ["i", "me", "my", "myself"], desc: "Point your right index finger inward touching the center of your own chest." },
            { sign: "WHERE", title: "WHERE", hands: "2-Hand", pose: "both_palms_up", aliases: ["where", "location", "place"], desc: "Raise both open hands side-by-side at chest level with palms facing UPWARD." },
            { sign: "WHAT", title: "WHAT", hands: "1-Hand", pose: "one_palm_up", aliases: ["what", "which"], desc: "Hold one open hand at chest level with palm facing UPWARD." },
            { sign: "WHEN", title: "WHEN", hands: "2-Hand", pose: "index_touch", aliases: ["when", "time"], desc: "Point both index fingers and touch their tips together horizontally." },
            { sign: "WHY", title: "WHY", hands: "1-Hand", pose: "y_hand", aliases: ["why", "reason"], desc: "Extend thumb and pinky finger ('Y' hand) near your temple/chest." },
            { sign: "HOW", title: "HOW", hands: "2-Hand", pose: "both_palms_up", aliases: ["how", "way"], desc: "Cup both hands and roll them outward toward palms-up." },
            { sign: "NAME", title: "NAME", hands: "2-Hand", pose: "index_touch", aliases: ["name", "called"], desc: "Extend index and middle fingers on both hands and tap them together twice." },
            { sign: "NICE", title: "NICE / WELCOME", hands: "2-Hand", pose: "palm_grind", aliases: ["nice", "welcome", "glad"], desc: "Slide your flat right palm gently forward across your flat left palm." },
            { sign: "MEET", title: "MEET", hands: "2-Hand", pose: "index_touch", aliases: ["meet", "meeting", "see you"], desc: "Hold both index fingers upright and bring them together until knuckles touch." },
            { sign: "EMERGENCY", title: "EMERGENCY", hands: "2-Hand", pose: "both_fists", aliases: ["emergency", "urgent", "danger", "alert"], desc: "Make two fists near upper chest and wave/shake them firmly." },
            { sign: "SICK", title: "SICK / UNWELL", hands: "1-Hand", pose: "cheek_thumb", aliases: ["sick", "ill", "unwell", "feverish"], desc: "Touch your forehead or temple gently with extended index/middle fingers." },
            { sign: "FEVER", title: "FEVER", hands: "1-Hand", pose: "forehead_hand", aliases: ["fever", "temperature", "hot"], desc: "Place the back of your open hand onto your forehead." },
            { sign: "PAIN", title: "PAIN / HURT", hands: "2-Hand", pose: "index_touch", aliases: ["pain", "hurt", "hurting", "ache"], desc: "Point both index fingers toward each other near chest with a slight twist." },
            { sign: "TIRED", title: "TIRED / REST", hands: "2-Hand", pose: "palms_down", aliases: ["tired", "rest", "exhausted", "sleepy"], desc: "Place both open hands gently on your chest and let shoulders droop slightly." },
            { sign: "FOOD", title: "FOOD / EAT", hands: "1-Hand", pose: "chin_forward", aliases: ["food", "eat", "meal", "hungry", "breakfast", "lunch"], desc: "Pinch your right fingertips together and tap near your mouth." },
            { sign: "WANT", title: "WANT", hands: "1-Hand", pose: "fist_pull", aliases: ["want", "desire", "wish"], desc: "Curve your fingers like a gentle claw and pull inward toward your chest." },
            { sign: "NEED", title: "NEED / MUST", hands: "1-Hand", pose: "hook_index", aliases: ["need", "must", "necessary", "required"], desc: "Bend your right index finger into a hook and dip it downward once." },
            { sign: "BAD", title: "NO / BAD", hands: "1-Hand", pose: "thumb_down", aliases: ["bad", "no", "wrong", "not good"], desc: "Make a fist with your right hand and point your THUMB straight DOWN." },
            { sign: "HAPPY", title: "HAPPY", hands: "2-Hand", pose: "chest_palm", aliases: ["happy", "glad", "smile"], desc: "Brush both flat open palms upward gently over your chest." }
        ];

        const QUICK_REPLY_SIGNS = ["GOOD", "STOP", "WATER", "DOCTOR", "MEDICINE", "HOSPITAL", "HELP", "THANK YOU", "TODAY", "TOMORROW"];

        let activeGuideItem = null;
        let lastGlossCount = 0;
        let lastGameScore = 0;

        // Clean SVG gesture illustrations
        function getPoseSvg(pose) {
            const common = 'width="58" height="58" viewBox="0 0 64 64" fill="none" stroke="#1D4ED8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"';
            if (pose === "thumb_up") return `<svg ${common}><path d="M22 30V52H44C47 52 49 49 49 46L52 34C52 30 49 28 45 28H35V16C35 12 31 10 29 13L22 30Z" fill="#DBEAFE"/><rect x="13" y="30" width="9" height="22" rx="2" fill="#93C5FD"/></svg>`;
            if (pose === "thumb_down") return `<svg ${common}><path d="M22 34V12H44C47 12 49 15 49 18L52 30C52 34 49 36 45 36H35V48C35 52 31 54 29 51L22 34Z" fill="#FEE2E2" stroke="#DC2626"/><rect x="13" y="12" width="9" height="22" rx="2" fill="#FCA5A5" stroke="#DC2626"/></svg>`;
            if (pose === "plus_cross") return `<svg ${common}><line x1="32" y1="12" x2="32" y2="52" stroke-width="5"/><line x1="12" y1="32" x2="52" y2="32" stroke-width="5"/><circle cx="32" cy="32" r="5" fill="#93C5FD"/></svg>`;
            if (pose === "fist_on_palm") return `<svg ${common}><rect x="12" y="42" width="40" height="8" rx="4" fill="#93C5FD"/><rect x="20" y="20" width="24" height="20" rx="6" fill="#DBEAFE"/><path d="M26 20V28M32 20V28M38 20V28"/></svg>`;
            if (pose === "point_forward") return `<svg ${common}><circle cx="32" cy="32" r="14" fill="#DBEAFE"/><path d="M32 10V26"/><path d="M26 16L32 10L38 16"/></svg>`;
            if (pose === "point_self") return `<svg ${common}><circle cx="32" cy="20" r="8" fill="#DBEAFE"/><path d="M18 52C18 41 46 41 46 52"/><path d="M48 34L34 42"/><path d="M39 36L34 42L41 44"/></svg>`;
            if (pose === "both_palms_up") return `<svg ${common}><path d="M10 38C10 44 26 44 26 38V24M38 38C38 44 54 44 54 38V24"/><path d="M18 16L18 28M14 20L18 16L22 20M46 16L46 28M42 20L46 16L50 20"/></svg>`;
            if (pose === "palms_down") return `<svg ${common}><rect x="10" y="26" width="18" height="10" rx="4" fill="#DBEAFE"/><rect x="36" y="26" width="18" height="10" rx="4" fill="#DBEAFE"/><path d="M19 42V50M15 46L19 50L23 46M45 42V50M41 46L45 50L49 46"/></svg>`;
            if (pose === "three_fingers") return `<svg ${common}><rect x="20" y="34" width="24" height="18" rx="6" fill="#DBEAFE"/><path d="M24 34V14M32 34V11M40 34V14"/></svg>`;
            if (pose === "wrist_pulse") return `<svg ${common}><rect x="12" y="34" width="38" height="12" rx="5" fill="#DBEAFE"/><path d="M34 14L28 34M40 16L34 34"/></svg>`;
            if (pose === "palm_grind") return `<svg ${common}><ellipse cx="32" cy="40" rx="20" ry="10" fill="#DBEAFE"/><circle cx="32" cy="30" r="7" fill="#93C5FD"/><path d="M24 22C29 18 35 18 40 22"/></svg>`;
            if (pose === "index_touch") return `<svg ${common}><path d="M10 32H28M54 32H36" stroke-width="4"/><circle cx="32" cy="32" r="4" fill="#93C5FD"/></svg>`;
            return `<svg ${common}><path d="M20 50V26C20 23 24 23 24 26V36M24 36V16C24 13 28 13 28 16V34M28 34V14C28 11 32 11 32 14V34M32 34V16C32 13 36 13 36 16V36M36 36V22C36 19 40 19 40 22V44C40 49 36 52 30 52H24C21 52 20 50 20 50Z" fill="#DBEAFE"/></svg>`;
        }

        function initQuickChips() {
            const box = document.getElementById('quickReplyChips');
            box.innerHTML = QUICK_REPLY_SIGNS.map(signName => {
                const item = SIGN_LIBRARY.find(x => x.sign === signName);
                const label = item ? item.title : signName;
                return `<button class="quick-chip" id="qchip_${signName.replace(' ','_')}" onclick="selectReplySign('${signName}')">${label}</button>`;
            }).join('');
        }
        initQuickChips();

        function handleReplySearch(query) {
            const q = query.trim().toLowerCase();
            document.getElementById('clearSearchBtn').style.display = q ? 'block' : 'none';
            const chipsBox = document.getElementById('quickReplyChips');

            if (!q) {
                initQuickChips();
                return;
            }

            const matches = SIGN_LIBRARY.filter(item =>
                item.sign.toLowerCase().includes(q) ||
                item.title.toLowerCase().includes(q) ||
                item.aliases.some(a => a.includes(q))
            ).slice(0, 8);

            if (matches.length === 0) {
                chipsBox.innerHTML = `<span style="font-size:12px; color:var(--text-muted);">No matching sign found. Try: okay, wait, water, doctor, medicine, hospital, help, thank you.</span>`;
                return;
            }

            chipsBox.innerHTML = matches.map(item =>
                `<button class="quick-chip" id="qchip_${item.sign.replace(' ','_')}" onclick="selectReplySign('${item.sign}')">${item.title}</button>`
            ).join('');

            // Automatically preview exact alias match (e.g. typing "okay" immediately shows GOOD!)
            const exact = matches.find(m => m.sign.toLowerCase() === q || m.aliases.includes(q));
            if (exact) {
                selectReplySign(exact.sign);
            }
        }

        async function selectReplySign(signName) {
            const item = SIGN_LIBRARY.find(x => x.sign === signName);
            if (!item) return;
            activeGuideItem = item;

            document.getElementById('guideSvgBox').innerHTML = getPoseSvg(item.pose);
            document.getElementById('guideSignTitle').innerText = item.title;
            document.getElementById('guideHandBadge').innerText = `${item.hands} Sign`;
            document.getElementById('guideStepsText').innerText = item.desc;
            document.getElementById('guidedReplyCard').classList.add('active');
            document.getElementById('guidedReplyCard').classList.remove('verified');
            document.getElementById('guideVerifyStatus').innerHTML = `<i class="fa-solid fa-camera"></i> Show this sign to the Deaf person (or hold in camera to verify)`;
            document.getElementById('clearSearchBtn').style.display = 'block';

            document.querySelectorAll('.quick-chip').forEach(el => el.classList.remove('selected'));
            const activeChip = document.getElementById(`qchip_${item.sign.replace(' ','_')}`);
            if (activeChip) activeChip.classList.add('selected');

            await fetch('/api/set_reply_guide', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ sign: item.sign })
            });
        }

        async function clearReplyGuide() {
            activeGuideItem = null;
            document.getElementById('replySearchInput').value = '';
            document.getElementById('clearSearchBtn').style.display = 'none';
            document.getElementById('guidedReplyCard').classList.remove('active', 'verified');
            initQuickChips();
            await fetch('/api/set_reply_guide', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ sign: '' })
            });
        }

        async function markReplyShown() {
            if (!activeGuideItem) return;
            await fetch('/api/log_reply_sign', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ sign: activeGuideItem.sign, label: activeGuideItem.title })
            });
            clearReplyGuide();
        }

        async function fetchTelemetry() {
            try {
                const res = await fetch('/api/telemetry');
                const data = await res.json();
                renderUI(data);
            } catch (e) {}
        }
        setInterval(fetchTelemetry, 120);

        function renderUI(data) {
            document.getElementById('fpsText').innerText = `${data.fps || 0} FPS`;
            document.getElementById('modelText').innerText = data.active_model || 'Random Forest';

            const activeSign = (data.current_holding_sign && data.current_holding_sign !== 'IDLE')
                ? data.current_holding_sign : (data.active_pred_sign || 'IDLE');
            document.getElementById('activeSignText').innerText = activeSign;
            document.getElementById('confText').innerText = `${data.confidence || 0}% confidence`;

            const handLabel = (data.has_left_hand && data.has_right_hand) ? "Two Hands Detected" :
                              (data.has_left_hand ? "Left Hand Detected" :
                              (data.has_right_hand ? "Right Hand Detected" : "No Hands in View"));
            document.getElementById('handsTag').innerText = handLabel;

            document.getElementById('holdBar').style.width = `${data.hold_pct || 0}%`;
            document.getElementById('holdPct').innerText = `${data.hold_pct || 0}%`;

            // Mode UI toggle
            const isGame = data.mode === "TUTOR";
            document.getElementById('tabTranslate').classList.toggle('active', !isGame);
            document.getElementById('tabGame').classList.toggle('active', isGame);
            document.getElementById('gameCard').classList.toggle('active', isGame);
            document.getElementById('replySearchPanel').style.display = isGame ? 'none' : 'flex';

            if (isGame && data.tutor) {
                document.getElementById('gameTarget').innerText = `SIGN: "${data.tutor.target}"`;
                document.getElementById('gameInstr').innerText = data.tutor.instruction;
                document.getElementById('gameScore').innerText = `Score: ${data.tutor.score} pts`;
            }

            // Live verification for Reply Guide
            if (activeGuideItem && data.reply_guide && data.reply_guide.sign === activeGuideItem.sign) {
                const card = document.getElementById('guidedReplyCard');
                const st = document.getElementById('guideVerifyStatus');
                if (data.reply_guide.matched) {
                    card.classList.add('verified');
                    st.innerHTML = `<i class="fa-solid fa-circle-check"></i> Verified on Camera! You signed ${activeGuideItem.title} accurately.`;
                }
            }

            // Gloss Chips
            const glossList = document.getElementById('glossList');
            if (data.gloss_sequence && data.gloss_sequence.length > 0) {
                glossList.innerHTML = data.gloss_sequence.map((g, i) =>
                    `<span class="gloss-chip">${g}</span>` + (i < data.gloss_sequence.length - 1 ? `<i class="fa-solid fa-arrow-right" style="font-size:11px; color:var(--text-muted);"></i>` : '')
                ).join('');
            } else {
                glossList.innerHTML = `<span style="color:var(--text-muted); font-size:13px;">Ready — sign in front of the camera to build a sentence.</span>`;
            }

            // English + Pure Regional Script Output
            document.getElementById('englishSentence').innerText = `"${data.english_translation}"`;
            const regEl = document.getElementById('regionalSentence');
            if (data.current_lang && data.current_lang !== 'ENGLISH' && data.regional_translation) {
                regEl.style.display = 'block';
                regEl.innerText = data.regional_translation;
            } else {
                regEl.style.display = 'none';
            }

            ["ENGLISH", "HINDI", "TELUGU", "TAMIL"].forEach(l => {
                const btn = document.getElementById(`lang_${l}`);
                if (btn) btn.classList.toggle('active', l === data.current_lang);
            });

            // Voice captions
            document.getElementById('hearingCaption').innerText = `"${data.hearing_text}"`;
            const micBtn = document.getElementById('micBtn');
            const micText = document.getElementById('micBtnText');
            micBtn.classList.toggle('recording', !!data.is_listening);
            micText.innerText = data.is_listening ? "Listening..." : "Press to Speak";

            // Conversation Log
            if (data.recent_log && data.recent_log.length > 0) {
                const chatBox = document.getElementById('chatHistory');
                chatBox.innerHTML = data.recent_log.map(item => {
                    const isDeaf = item.speaker === "DEAF SIGNER";
                    return `<div class="chat-item ${isDeaf ? 'deaf' : 'staff'}">
                        <strong>${item.speaker} · ${item.time}</strong>
                        ${item.text}
                    </div>`;
                }).join('');
            }
        }

        async function switchMode(targetMode) {
            const res = await fetch('/api/set_mode', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ mode: targetMode })
            });
            if (targetMode === 'TUTOR') clearReplyGuide();
        }

        async function setLanguage(lang) {
            await fetch('/api/set_language', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ lang })
            });
        }

        async function speakNow() { await fetch('/api/speak', { method: 'POST' }); }
        async function startVoiceReply() { await fetch('/api/listen', { method: 'POST' }); }
        async function undoSign() { await fetch('/api/undo', { method: 'POST' }); }
        async function clearSigns() { await fetch('/api/clear', { method: 'POST' }); }
        async function toggleModel() { await fetch('/api/toggle_model', { method: 'POST' }); }
        async function toggleSkeleton() {
            const res = await fetch('/api/toggle_landmarks', { method: 'POST' });
            const d = await res.json();
            document.getElementById('skelText').innerText = `Skeleton: ${d.landmarks ? 'ON' : 'OFF'}`;
        }
        function downloadLog() { window.location.href = '/api/download_log'; }

        function openDictionary() {
            const grid = document.getElementById('dictGrid');
            grid.innerHTML = SIGN_LIBRARY.map(s => `
                <div class="dict-item" onclick="selectReplySign('${s.sign}'); closeDictionary(); switchMode('TRANSLATE');">
                    <div style="font-size:11px; font-weight:700; color:var(--blue);">${s.hands}</div>
                    <div style="font-size:15px; font-weight:800; color:var(--text-dark); margin:2px 0;">${s.title}</div>
                    <div style="font-size:12.5px; color:var(--text-body);">${s.desc}</div>
                </div>
            `).join('');
            document.getElementById('dictModal').style.display = 'flex';
        }
        function closeDictionary() { document.getElementById('dictModal').style.display = 'none'; }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_PAGE)


@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/telemetry')
def api_telemetry():
    if dashboard is None:
        return jsonify({})
    return jsonify(dashboard.get_telemetry())


@app.route('/api/speak', methods=['POST'])
def api_speak():
    if dashboard:
        dashboard.speak_current()
    return jsonify({"status": "ok"})


@app.route('/api/listen', methods=['POST'])
def api_listen():
    if dashboard:
        dashboard.start_listening_to_hearing()
    return jsonify({"status": "ok"})


@app.route('/api/clear', methods=['POST'])
def api_clear():
    if dashboard:
        dashboard.reset_sentence()
    return jsonify({"status": "ok"})


@app.route('/api/undo', methods=['POST'])
def api_undo():
    if dashboard:
        dashboard.undo_last_sign()
    return jsonify({"status": "ok"})


@app.route('/api/toggle_model', methods=['POST'])
def api_toggle_model():
    if dashboard:
        dashboard.toggle_model()
    return jsonify({"status": "ok", "model": dashboard.active_model_name})


@app.route('/api/set_mode', methods=['POST'])
def api_set_mode():
    data = request.get_json() or {}
    target = (data.get("mode") or "TRANSLATE").upper()
    if dashboard and target in ("TRANSLATE", "TUTOR") and dashboard.mode != target:
        dashboard.toggle_mode()
    return jsonify({"status": "ok", "mode": dashboard.mode if dashboard else target})


@app.route('/api/toggle_mode', methods=['POST'])
def api_toggle_mode():
    if dashboard:
        dashboard.toggle_mode()
    return jsonify({"status": "ok", "mode": dashboard.mode})


@app.route('/api/toggle_landmarks', methods=['POST'])
def api_toggle_landmarks():
    if dashboard:
        dashboard.show_landmarks = not dashboard.show_landmarks
    return jsonify({"status": "ok", "landmarks": dashboard.show_landmarks})


@app.route('/api/set_language', methods=['POST'])
def api_set_language():
    data = request.get_json() or {}
    lang = data.get("lang", "ENGLISH")
    if dashboard:
        dashboard.set_language(lang)
    return jsonify({"status": "ok", "language": dashboard.current_lang})


@app.route('/api/set_reply_guide', methods=['POST'])
def api_set_reply_guide():
    data = request.get_json() or {}
    sign = data.get("sign", "")
    if dashboard:
        dashboard.set_reply_guide(sign)
    return jsonify({"status": "ok", "sign": dashboard.reply_guide_sign if dashboard else ""})


@app.route('/api/log_reply_sign', methods=['POST'])
def api_log_reply_sign():
    data = request.get_json() or {}
    sign = data.get("sign", "")
    label = data.get("label", sign)
    if dashboard and sign:
        dashboard.log_reply_sign(sign, label)
    return jsonify({"status": "ok"})


@app.route('/api/download_log')
def api_download_log():
    if dashboard:
        dashboard.export_session_log()
    log_path = os.path.abspath("SignBridge_Session_Log.txt")
    if os.path.exists(log_path):
        return send_file(log_path, as_attachment=True, download_name="SignBridge_Consultation_Record.txt")
    return "Log file not generated yet", 404


def launch_web_studio(port=5000):
    global dashboard, is_running
    dashboard = SignBridgeDashboard()

    threading.Thread(target=camera_stream_worker, daemon=True).start()

    def open_browser():
        time.sleep(1.4)
        webbrowser.open(f"http://127.0.0.1:{port}")

    threading.Thread(target=open_browser, daemon=True).start()

    print("\n" + "=" * 70)
    print("  SignBridge v4.0: Two-Way ISL Communication App Online")
    print(f"  Live URL: http://127.0.0.1:{port}")
    print("=" * 70 + "\n")

    try:
        app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
    finally:
        is_running = False


if __name__ == "__main__":
    launch_web_studio()
