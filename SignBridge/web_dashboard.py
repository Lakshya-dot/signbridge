"""
SignBridge v4.4 - Clean White Two-Way Sign Language Communicator
Designed for Hospitals, Police Stations, Bus Stations & ISL Education.

Features:
- Clean pure-white accessible UI
- Live ML Classifier Telemetry comparing Random Forest (220 Trees) vs SVM (RBF Kernel, C=18)
- Kinematic Velocity Gate + 0.85s Hold Bar + 1.20s Cooldown Time Gap between signs
- Pure native script translations (Hindi, Telugu, Tamil) with zero English transliteration
- Bidirectional "Reply in Sign Language" Search Bar with real ISL GIFs, hand-pose photos,
  step-by-step instructions, and live camera verification
- Detailed Visual Sign Reference Dictionary (with Doctor, Police, Bus & A-Z Chart filters)
- Custom-named, timestamped Conversation Save & Saved History Viewer
"""

import io
import os
import sys
import time
import threading
import cv2
import numpy as np
import webbrowser
from functools import lru_cache
from flask import Flask, Response, jsonify, request, send_file, render_template_string

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from SignBridge.live_dashboard import SignBridgeDashboard

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")

dashboard = None
camera_lock = threading.Lock()
frame_cond = threading.Condition(camera_lock)
current_frame_bytes = None
frame_seq_id = 0
is_running = True


def _publish_status_frame(title: str, subtitle: str = ""):
    global current_frame_bytes, frame_seq_id
    canvas = np.full((540, 960, 3), (248, 250, 252), dtype=np.uint8)
    cv2.putText(canvas, title, (250, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 118, 110), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (71, 85, 105), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if ok:
        with frame_cond:
            current_frame_bytes = buf.tobytes()
            frame_seq_id += 1
            frame_cond.notify_all()


def _open_camera():
    candidates = [(0,), (0, cv2.CAP_DSHOW), (1,), (1, cv2.CAP_DSHOW)]
    for args in candidates:
        c = cv2.VideoCapture(*args)
        if c.isOpened():
            c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            c.set(cv2.CAP_PROP_FPS, 30)
            ret, frm = c.read()
            if ret and frm is not None:
                return c
        c.release()
    return None


def camera_stream_worker():
    global current_frame_bytes, frame_seq_id, is_running, dashboard
    _publish_status_frame("Starting Camera...", "Please wait 2 seconds")

    while is_running:
        cap = _open_camera()
        if cap is None:
            print("[SignBridge Web] Warning: Camera unavailable, retrying in 1.5s...")
            _publish_status_frame("Waiting for Webcam...", "Close other apps using camera; retrying")
            time.sleep(1.5)
            continue

        latest_raw = {"frame": None, "seq": 0}
        raw_cond = threading.Condition()
        grab_state = {"alive": True, "last_ok": time.time()}

        def _grab_loop(capture, state):
            fail_count = 0
            while is_running and state["alive"] and capture.isOpened():
                ret, frm = capture.read()
                if ret and frm is not None:
                    fail_count = 0
                    state["last_ok"] = time.time()
                    with raw_cond:
                        latest_raw["frame"] = frm
                        latest_raw["seq"] += 1
                        raw_cond.notify()
                else:
                    fail_count += 1
                    if fail_count >= 25:
                        state["alive"] = False
                        break
                    time.sleep(0.015)

        threading.Thread(target=_grab_loop, args=(cap, grab_state), daemon=True).start()
        print("[SignBridge Web] High-FPS white-theme communication studio started.")
        last_grabbed_seq = 0

        while is_running and grab_state["alive"] and cap.isOpened():
            with raw_cond:
                if latest_raw["seq"] == last_grabbed_seq:
                    raw_cond.wait(timeout=0.1)
                if latest_raw["seq"] == last_grabbed_seq or latest_raw["frame"] is None:
                    # Watchdog: if camera hangs (e.g. Windows sleep/wake) for >3.5s, reconnect cleanly
                    if (time.time() - grab_state["last_ok"]) > 3.5:
                        print("[SignBridge Web] Camera feed stalled (>3.5s); reconnecting...")
                        grab_state["alive"] = False
                        break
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

        grab_state["alive"] = False
        cap.release()
        if is_running:
            _publish_status_frame("Reconnecting Webcam...", "Restoring live video feed")
            time.sleep(0.4)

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
    <title>SignBridge — Two-Way ISL Communication App</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Devanagari:wght@500;700&family=Noto+Sans+Telugu:wght@500;700&family=Noto+Sans+Tamil:wght@500;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

    <style>
        :root {
            --bg-page: #FFFFFF;
            --bg-card: #FFFFFF;
            --bg-subtle: #F8FAFC;
            --border: #E2E8F0;
            --border-strong: #CBD5E1;

            --text-dark: #0F172A;
            --text-body: #334155;
            --text-muted: #64748B;

            --teal: #0F766E;
            --teal-soft: #F0FDFA;
            --teal-border: #99F6E4;

            --blue: #1D4ED8;
            --blue-soft: #EFF6FF;
            --blue-border: #BFDBFE;

            --green: #15803D;
            --green-soft: #F0FDF4;
            --green-border: #BBF7D0;

            --amber: #B45309;
            --amber-soft: #FFFBEB;
            --amber-border: #FDE68A;

            --purple: #6D28D9;
            --purple-soft: #F5F3FF;
            --purple-border: #DDD6FE;

            --red: #DC2626;
            --shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            --shadow-md: 0 6px 20px rgba(15, 23, 42, 0.08);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: var(--bg-page);
            color: var(--text-dark);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            -webkit-font-smoothing: antialiased;
        }

        /* ================= SIMPLE CLEAN WHITE HEADER ================= */
        header {
            background: #FFFFFF;
            border-bottom: 1px solid var(--border);
            padding: 12px 28px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            position: sticky;
            top: 0;
            z-index: 40;
        }

        .brand-wrap { display: flex; align-items: center; gap: 11px; }
        .brand-logo {
            width: 38px; height: 38px; border-radius: 9px;
            background: var(--teal); color: #FFFFFF;
            display: flex; align-items: center; justify-content: center; font-size: 18px;
        }
        .brand-name { font-size: 18px; font-weight: 800; color: var(--text-dark); }
        .brand-desc { font-size: 12px; color: var(--text-muted); }

        .mode-tabs {
            display: inline-flex; background: var(--bg-subtle);
            padding: 4px; border-radius: 10px; border: 1px solid var(--border); gap: 4px;
        }
        .mode-tab {
            border: none; background: transparent; padding: 7px 14px; border-radius: 7px;
            font-size: 13px; font-weight: 600; color: var(--text-muted); cursor: pointer;
            display: inline-flex; align-items: center; gap: 7px;
        }
        .mode-tab.active { background: #FFFFFF; color: var(--text-dark); box-shadow: var(--shadow); }
        .mode-tab.active.game-tab { color: var(--purple); }

        .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

        .clean-btn {
            background: #FFFFFF; border: 1px solid var(--border); color: var(--text-body);
            padding: 7px 12px; border-radius: 8px; font-size: 12.5px; font-weight: 600;
            cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
        }
        .clean-btn:hover { background: var(--bg-subtle); border-color: var(--border-strong); }

        .fps-pill {
            background: var(--green-soft); border: 1px solid var(--green-border); color: var(--green);
            padding: 6px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
            display: inline-flex; align-items: center; gap: 6px;
        }
        .live-dot { width: 7px; height: 7px; border-radius: 50%; background: #16A34A; }

        /* ================= MAIN TWO-COLUMN WORKSPACE ================= */
        main {
            max-width: 1460px; width: 100%; margin: 0 auto; padding: 20px 26px;
            display: grid; grid-template-columns: 1.08fr 0.92fr; gap: 22px; flex: 1;
        }
        @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }

        .white-card {
            background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px;
            padding: 20px; box-shadow: var(--shadow); display: flex; flex-direction: column; gap: 14px;
        }

        .section-head {
            display: flex; align-items: center; justify-content: space-between;
            gap: 10px; padding-bottom: 11px; border-bottom: 1px solid var(--border);
        }
        .section-head-left { display: flex; align-items: center; gap: 10px; }
        .icon-circle {
            width: 34px; height: 34px; border-radius: 9px;
            display: flex; align-items: center; justify-content: center; font-size: 15px;
        }
        .icon-teal { background: var(--teal-soft); color: var(--teal); border: 1px solid var(--teal-border); }
        .icon-blue { background: var(--blue-soft); color: var(--blue); border: 1px solid var(--blue-border); }
        .section-title { font-size: 15px; font-weight: 700; color: var(--text-dark); }
        .section-sub { font-size: 12px; color: var(--text-muted); }

        /* ================= CAMERA STAGE ================= */
        .camera-box {
            position: relative; width: 100%; aspect-ratio: 16 / 9;
            background: #0F172A; border-radius: 12px; overflow: hidden; border: 1px solid var(--border);
        }
        .camera-box img { width: 100%; height: 100%; object-fit: cover; display: block; }

        .cam-badge-top {
            position: absolute; top: 10px; left: 10px; right: 10px;
            display: flex; justify-content: space-between; align-items: center; pointer-events: none;
        }
        .cam-sign-pill {
            background: rgba(255, 255, 255, 0.96); color: var(--text-dark);
            padding: 6px 13px; border-radius: 8px; font-size: 13px; font-weight: 700;
            box-shadow: var(--shadow-md); display: inline-flex; align-items: center; gap: 7px;
        }
        .cam-sign-pill span { color: var(--teal); font-weight: 800; font-size: 15px; }
        .cam-conf-pill {
            background: rgba(15, 23, 42, 0.8); color: #FFFFFF;
            padding: 5px 10px; border-radius: 7px; font-size: 12px; font-weight: 600;
        }

        /* Hold & Cooldown Bar */
        .hold-row {
            display: flex; align-items: center; gap: 12px;
            background: var(--bg-subtle); padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border);
        }
        .hold-row.cooldown-state { background: var(--amber-soft); border-color: var(--amber-border); }
        .hold-label { font-size: 12px; font-weight: 600; color: var(--text-body); white-space: nowrap; }
        .hold-track { flex: 1; height: 9px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
        .hold-fill {
            height: 100%; width: 0%; background: #16A34A; border-radius: 999px; transition: width 0.08s linear;
        }
        .hold-row.cooldown-state .hold-fill { background: #D97706; }
        .hold-pct { font-size: 12px; font-weight: 700; color: var(--green); min-width: 46px; text-align: right; }

        /* Live ML Model Card (RF vs SVM Transparency) */
        .ml-telemetry-box {
            background: var(--bg-subtle); border: 1px solid var(--border);
            border-radius: 11px; padding: 10px 14px; display: flex; flex-direction: column; gap: 7px;
        }
        .ml-head {
            display: flex; align-items: center; justify-content: space-between;
            gap: 8px; flex-wrap: wrap; font-size: 11.5px; color: var(--text-muted);
        }
        .ml-head strong { color: var(--text-dark); }
        .ml-bars { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
        .ml-bar-item {
            background: #FFFFFF; border: 1px solid var(--border); border-radius: 7px; padding: 5px 8px;
            font-size: 11.5px; display: flex; flex-direction: column; gap: 3px;
        }
        .ml-bar-track { height: 4px; background: #E2E8F0; border-radius: 4px; overflow: hidden; }
        .ml-bar-fill { height: 100%; background: var(--blue); border-radius: 4px; }

        /* Gloss Stream */
        .gloss-box {
            background: #FFFFFF; border: 1px solid var(--border); border-radius: 12px;
            padding: 11px 14px; display: flex; flex-direction: column; gap: 7px;
        }
        .gloss-top {
            display: flex; justify-content: space-between; align-items: center;
            font-size: 11px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.4px;
        }
        .gloss-list { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-height: 32px; }
        .gloss-chip {
            background: var(--teal-soft); color: var(--teal); border: 1px solid var(--teal-border);
            padding: 4px 10px; border-radius: 6px; font-size: 13px; font-weight: 700;
        }

        /* ================= TRANSLATION CARD ================= */
        .translation-card {
            background: var(--teal-soft); border: 1px solid var(--teal-border);
            border-radius: 14px; padding: 16px 18px; display: flex; flex-direction: column; gap: 8px;
        }
        .translation-eyebrow { font-size: 11px; font-weight: 700; color: var(--teal); text-transform: uppercase; }
        .english-output { font-size: 22px; font-weight: 800; color: var(--text-dark); line-height: 1.3; }
        .regional-output {
            font-size: 22px; font-weight: 700; color: var(--teal); line-height: 1.45;
            font-family: 'Noto Sans Telugu', 'Noto Sans Devanagari', 'Noto Sans Tamil', 'Inter', sans-serif;
        }
        .lang-bar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
        .lang-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
        .lang-btn {
            background: #FFFFFF; border: 1px solid var(--border); color: var(--text-body);
            padding: 6px 12px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer;
        }
        .lang-btn.active { background: var(--teal); color: #FFFFFF; border-color: var(--teal); }
        .speak-primary-btn {
            background: var(--teal); color: #FFFFFF; border: none; padding: 8px 15px;
            border-radius: 8px; font-size: 13px; font-weight: 700; cursor: pointer;
            display: inline-flex; align-items: center; gap: 7px;
        }

        /* ================= RIGHT COLUMN: REPLY IN ISL WITH REAL PICTURES ================= */
        .reply-search-panel {
            background: var(--blue-soft); border: 1px solid var(--blue-border);
            border-radius: 14px; padding: 15px 17px; display: flex; flex-direction: column; gap: 11px;
        }
        .panel-label { font-size: 12px; font-weight: 700; color: var(--blue); }

        .search-input-wrap { position: relative; display: flex; align-items: center; }
        .search-input-wrap i { position: absolute; left: 13px; color: var(--text-muted); font-size: 14px; }
        .reply-search-input {
            width: 100%; padding: 10px 36px; border-radius: 9px; border: 1px solid var(--blue-border);
            background: #FFFFFF; font-size: 13.5px; color: var(--text-dark); outline: none;
        }
        .reply-search-input:focus { border-color: var(--blue); box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12); }
        .clear-search-x {
            position: absolute; right: 10px; border: none; background: transparent;
            color: var(--text-muted); cursor: pointer; padding: 4px 6px; display: none;
        }

        .quick-reply-chips { display: flex; flex-wrap: wrap; gap: 6px; }
        .quick-chip {
            background: #FFFFFF; border: 1px solid var(--blue-border); color: var(--blue);
            padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; cursor: pointer;
        }
        .quick-chip:hover, .quick-chip.selected { background: var(--blue); color: #FFFFFF; border-color: var(--blue); }

        /* Guided Sign Card with REAL Image/GIF beside Instructions */
        .guided-reply-card {
            background: #FFFFFF; border: 2px solid var(--blue); border-radius: 12px;
            padding: 13px 15px; display: none; flex-direction: column; gap: 10px; box-shadow: var(--shadow-md);
        }
        .guided-reply-card.active { display: flex; }
        .guided-reply-card.verified { border-color: #16A34A; background: var(--green-soft); }

        .guide-body-split { display: grid; grid-template-columns: 145px 1fr; gap: 14px; align-items: start; }
        @media (max-width: 640px) { .guide-body-split { grid-template-columns: 1fr; } }

        .guide-media-box {
            border-radius: 10px; overflow: hidden; border: 1px solid var(--border);
            background: #F8FAFC; display: flex; flex-direction: column; align-items: center;
        }
        .guide-media-box img { width: 100%; height: 115px; object-fit: cover; display: block; background: #FFFFFF; }
        .media-switch-tabs {
            display: flex; width: 100%; border-top: 1px solid var(--border); background: #F1F5F9;
        }
        .media-tab-btn {
            flex: 1; border: none; background: transparent; font-size: 10.5px; font-weight: 700;
            padding: 4px; cursor: pointer; color: var(--text-muted);
        }
        .media-tab-btn.active { background: #FFFFFF; color: var(--blue); }

        .guide-sign-heading { font-size: 17px; font-weight: 800; color: var(--text-dark); }
        .guide-hand-pill {
            display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px;
            border-radius: 5px; background: var(--bg-subtle); color: var(--text-body); margin: 3px 0 5px 0;
        }
        .guide-steps { font-size: 13px; color: var(--text-body); line-height: 1.45; }
        .guide-sentences {
            margin-top: 6px; padding: 6px 9px; background: var(--bg-subtle); border-radius: 7px;
            font-size: 11.5px; color: var(--text-body); border: 1px solid var(--border);
        }

        .guide-footer-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: 8px; padding-top: 8px; border-top: 1px solid var(--border); flex-wrap: wrap;
        }
        .guide-status-text { font-size: 12px; font-weight: 600; color: var(--blue); }
        .guided-reply-card.verified .guide-status-text { color: var(--green); }

        /* Voice Reply */
        .voice-reply-card {
            background: var(--bg-subtle); border: 1px solid var(--border);
            border-radius: 13px; padding: 13px 16px; display: flex; flex-direction: column; gap: 8px;
        }
        .voice-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
        .mic-btn {
            background: var(--text-dark); color: #FFFFFF; border: none; padding: 7px 14px;
            border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer;
            display: inline-flex; align-items: center; gap: 6px;
        }
        .mic-btn.recording { background: var(--red); }
        .caption-display {
            background: #FFFFFF; border: 1px solid var(--border); border-radius: 9px;
            padding: 10px 13px; font-size: 15px; font-weight: 600; color: var(--text-dark); min-height: 44px;
        }

        /* Learn ISL Game Card */
        .game-mode-card {
            background: var(--purple-soft); border: 1px solid var(--purple-border);
            border-radius: 13px; padding: 15px 17px; display: none; flex-direction: column; gap: 8px;
        }
        .game-mode-card.active { display: flex; }
        .game-word { font-size: 21px; font-weight: 800; color: var(--purple); }

        /* Conversation Log & Bottom Buttons */
        .chat-box {
            background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 12px;
            padding: 11px 13px; max-height: 155px; overflow-y: auto; display: flex; flex-direction: column; gap: 7px; flex: 1;
        }
        .chat-item {
            background: #FFFFFF; border: 1px solid var(--border); border-radius: 8px;
            padding: 7px 11px; font-size: 12.5px; line-height: 1.4;
        }
        .chat-item strong { font-size: 10.5px; display: block; margin-bottom: 2px; text-transform: uppercase; }
        .chat-item.deaf strong { color: var(--teal); }
        .chat-item.staff strong { color: var(--blue); }

        .bottom-actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }

        /* ================= MODALS (DICTIONARY, SAVE CONVERSATION, SAVED HISTORY) ================= */
        .modal-bg {
            position: fixed; inset: 0; background: rgba(15, 23, 42, 0.45); backdrop-filter: blur(3px);
            z-index: 80; display: none; align-items: center; justify-content: center; padding: 20px;
        }
        .modal-card {
            background: #FFFFFF; border-radius: 16px; max-width: 980px; width: 100%; max-height: 88vh;
            display: flex; flex-direction: column; box-shadow: var(--shadow-md); border: 1px solid var(--border);
        }
        .modal-head {
            padding: 15px 22px; border-bottom: 1px solid var(--border);
            display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
        }
        .modal-filters {
            padding: 10px 22px; border-bottom: 1px solid var(--border); background: var(--bg-subtle);
            display: flex; gap: 8px; flex-wrap: wrap; align-items: center; justify-content: space-between;
        }
        .filter-btn {
            background: #FFFFFF; border: 1px solid var(--border); padding: 5px 12px;
            border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer; color: var(--text-body);
        }
        .filter-btn.active { background: var(--teal); color: #FFFFFF; border-color: var(--teal); }

        .modal-grid {
            padding: 18px 22px; overflow-y: auto;
            display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr)); gap: 14px;
        }
        .dict-card {
            border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
            background: #FFFFFF; display: flex; flex-direction: column; cursor: pointer;
            transition: transform 0.12s ease, border-color 0.12s ease;
        }
        .dict-card:hover { border-color: var(--blue); transform: translateY(-2px); box-shadow: var(--shadow-md); }
        .dict-card-img { width: 100%; height: 150px; object-fit: cover; background: #F8FAFC; border-bottom: 1px solid var(--border); }
        .dict-card-body { padding: 11px 13px; display: flex; flex-direction: column; gap: 4px; }
        .dict-cat-tag { font-size: 10.5px; font-weight: 700; color: var(--blue); text-transform: uppercase; }
        .dict-title { font-size: 15px; font-weight: 800; color: var(--text-dark); }
        .dict-how { font-size: 12.5px; color: var(--text-body); line-height: 1.4; }
        .dict-sentence {
            margin-top: 4px; font-size: 11.5px; color: var(--teal); font-weight: 600;
            background: var(--teal-soft); padding: 4px 8px; border-radius: 6px;
        }
    </style>
</head>
<body>

    <header>
        <div class="brand-wrap">
            <div class="brand-logo"><i class="fa-solid fa-hands-asl-interpreting"></i></div>
            <div>
                <div class="brand-name">SignBridge</div>
                <div class="brand-desc">Two-Way ISL Communicator · Hospitals, Police & Bus Stations</div>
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
            <button class="clean-btn" onclick="toggleModel()" id="modelBtn" title="Switch active ML classifier live between Random Forest and SVM (RBF)">
                <i class="fa-solid fa-microchip"></i> ML: <span id="modelText">Random Forest</span>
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
                        <div class="section-sub">Hold each sign steady until the bar turns 100% green, then pause ~1s for next sign</div>
                    </div>
                </div>
                <span class="clean-btn" style="cursor:default; background: var(--bg-subtle);" id="handsTag">Detecting hands...</span>
            </div>

            <div class="camera-box">
                <img id="liveCamImg" src="/video_feed" alt="Live Camera Feed" onerror="setTimeout(() => { this.src = '/video_feed?r=' + Date.now(); }, 1000);">
                <div class="cam-badge-top">
                    <div class="cam-sign-pill">
                        Active Sign: <span id="activeSignText">IDLE</span>
                    </div>
                    <div class="cam-conf-pill" id="confText">0% confidence</div>
                </div>
            </div>

            <!-- Smooth 0.85s Hold Bar + 1.2s Cooldown Gap -->
            <div class="hold-row" id="holdRow">
                <span class="hold-label" id="holdLabelText">Hold steady (0.85s) until 100% green</span>
                <div class="hold-track">
                    <div class="hold-fill" id="holdBar"></div>
                </div>
                <span class="hold-pct" id="holdPct">0%</span>
            </div>

            <!-- Live ML Classifier Telemetry (Shows Random Forest vs SVM RBF live) -->
            <div class="ml-telemetry-box">
                <div class="ml-head">
                    <span><strong id="mlDescText">Random Forest (220 Trees · Gini Split · 98.3% Test Acc · ~1.5ms)</strong></span>
                    <button class="clean-btn" style="padding:2px 8px; font-size:11px;" onclick="toggleModel()">
                        Switch to <span id="otherModelName">SVM (RBF)</span>
                    </button>
                </div>
                <div class="ml-bars" id="mlTop3Bars">
                    <div class="ml-bar-item"><span style="color:var(--text-muted);">Raise hands to inspect live ML class probabilities</span></div>
                </div>
            </div>

            <!-- Detected Gloss Sequence -->
            <div class="gloss-box">
                <div class="gloss-top">
                    <span>Committed Sign Words</span>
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
                    <span style="color:var(--text-muted); font-size:13px;">Ready — hold a sign steady in front of the camera.</span>
                </div>
            </div>

            <!-- Synthesized Sentence Output -->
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
                    <button class="speak-primary-btn" id="speakAloudBtn" onclick="speakNow()">
                        <i class="fa-solid fa-volume-high"></i> <span id="speakAloudLabel">Speak Aloud</span>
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
                        <div class="section-sub">Search how to sign back (with real pictures &amp; GIFs) or reply via Voice Captions</div>
                    </div>
                </div>
            </div>

            <!-- Learn ISL Game Card -->
            <div class="game-mode-card" id="gameCard">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:800; text-transform:uppercase; color:var(--purple);">
                        <i class="fa-solid fa-trophy"></i> Learn ISL Fun Challenge
                    </span>
                    <span style="font-size:13px; font-weight:800; color:var(--green);" id="gameScore">Score: 0 pts</span>
                </div>
                <div class="game-word" id="gameTarget">SIGN: "HELP"</div>
                <div style="font-size:13px; color:var(--text-body);" id="gameInstr">Rest your RIGHT fist on top of flat LEFT palm.</div>
            </div>

            <!-- Reply in Sign Language Search + Visual Guide -->
            <div class="reply-search-panel" id="replySearchPanel">
                <div class="panel-label">
                    <span><i class="fa-solid fa-magnifying-glass"></i> Search Sign to Reply Back (Shows Photo/GIF + How To Do It)</span>
                </div>

                <div class="search-input-wrap">
                    <i class="fa-solid fa-search"></i>
                    <input type="text" class="reply-search-input" id="replySearchInput"
                           placeholder="Search e.g. today, okay, where, what, police, bus, doctor, medicine, wait..."
                           oninput="handleReplySearch(this.value)">
                    <button class="clear-search-x" id="clearSearchBtn" onclick="clearReplyGuide()">
                        <i class="fa-solid fa-xmark"></i>
                    </button>
                </div>

                <div class="quick-reply-chips" id="quickReplyChips"></div>

                <!-- Guided Sign Visual Card -->
                <div class="guided-reply-card" id="guidedReplyCard">
                    <div class="guide-body-split">
                        <div class="guide-media-box">
                            <img id="guideImgPreview" src="" alt="ISL Sign Reference">
                            <div class="media-switch-tabs" id="guideMediaTabs" style="display:none;">
                                <button class="media-tab-btn active" id="tabMediaPose" onclick="switchGuideMedia('pose')">Hand Diagram</button>
                                <button class="media-tab-btn" id="tabMediaGif" onclick="switchGuideMedia('gif')">Real GIF</button>
                            </div>
                        </div>

                        <div>
                            <div class="guide-sign-heading" id="guideSignTitle">TODAY</div>
                            <span class="guide-hand-pill" id="guideHandBadge">2-Hand Sign</span>
                            <div class="guide-steps" id="guideStepsText">Hold both Y-hands or palms downward at chest level.</div>
                            <div class="guide-sentences" id="guideSentencesBox">
                                <strong>Possible Sentence:</strong> "We will meet today."
                            </div>
                        </div>
                    </div>

                    <div class="guide-footer-row">
                        <span class="guide-status-text" id="guideVerifyStatus">
                            <i class="fa-solid fa-camera"></i> Show this sign to the Deaf person (or hold on camera to verify)
                        </span>
                        <div style="display:flex; gap:6px;">
                            <button class="clean-btn" style="padding:5px 10px; font-size:12px;" onclick="markReplyShown()">
                                <i class="fa-solid fa-check"></i> Log Reply
                            </button>
                            <button class="clean-btn" style="padding:5px 10px; font-size:12px;" onclick="clearReplyGuide()">
                                Close
                            </button>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Voice Reply Card -->
            <div class="voice-reply-card">
                <div class="voice-top">
                    <span style="font-size:12.5px; font-weight:700; color:var(--text-body);">
                        <i class="fa-solid fa-microphone"></i> Or Speak into Microphone (Live Subtitles for Deaf User)
                    </span>
                    <button class="mic-btn" id="micBtn" onclick="startVoiceReply()">
                        <i class="fa-solid fa-microphone"></i> <span id="micBtnText">Press to Speak</span>
                    </button>
                </div>
                <div class="caption-display" id="hearingCaption">
                    "Press 'Press to Speak' and talk clearly to display captions..."
                </div>
            </div>

            <!-- Conversation Log -->
            <div style="display:flex; flex-direction:column; gap:7px; flex:1;">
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

            <!-- Bottom Actions -->
            <div class="bottom-actions">
                <button class="clean-btn" style="justify-content:center; padding:9px;" onclick="openSaveModal()">
                    <i class="fa-solid fa-floppy-disk"></i> Save Conversation
                </button>
                <button class="clean-btn" style="justify-content:center; padding:9px;" onclick="openHistoryModal()">
                    <i class="fa-solid fa-clock-rotate-left"></i> Saved History
                </button>
                <button class="clean-btn" style="justify-content:center; padding:9px;" onclick="openDictionary()">
                    <i class="fa-solid fa-images"></i> Sign Picture Guide
                </button>
            </div>
        </div>
    </main>

    <!-- MODAL 1: Detailed Visual Sign Dictionary (Photos + GIFs + Sentences + A-Z Chart) -->
    <div class="modal-bg" id="dictModal" onclick="if(event.target.id==='dictModal') closeDictionary()">
        <div class="modal-card">
            <div class="modal-head">
                <div>
                    <h3 style="font-size:17px; font-weight:800;">SignBridge Visual Reference Dictionary (35 Signs + A–Z Chart)</h3>
                    <p style="font-size:12px; color:var(--text-muted);">Click any sign card to use it in Reply Guide and view real hand placement</p>
                </div>
                <button class="clean-btn" onclick="closeDictionary()"><i class="fa-solid fa-xmark"></i> Close</button>
            </div>
            <div class="modal-filters">
                <div style="display:flex; gap:6px; flex-wrap:wrap;" id="dictFilterRow">
                    <button class="filter-btn active" onclick="filterDict('all', this)">All 35 Signs</button>
                    <button class="filter-btn" onclick="filterDict('basic', this)">Basic &amp; Conversation</button>
                    <button class="filter-btn" onclick="filterDict('medical', this)">Hospital / Doctor</button>
                    <button class="filter-btn" onclick="filterDict('police', this)">Police Station</button>
                    <button class="filter-btn" onclick="filterDict('bus', this)">Bus &amp; Travel</button>
                    <button class="filter-btn" onclick="filterDict('chart', this)">A–Z Alphabet Chart</button>
                </div>
                <input type="text" id="dictModalSearch" placeholder="Filter signs..."
                       style="padding:5px 11px; border:1px solid var(--border); border-radius:7px; font-size:12.5px;"
                       oninput="renderDictionaryCards()">
            </div>
            <div class="modal-grid" id="dictGrid"></div>
        </div>
    </div>

    <!-- MODAL 2: Save Named Conversation with Timestamp -->
    <div class="modal-bg" id="saveModal" onclick="if(event.target.id==='saveModal') closeSaveModal()">
        <div class="modal-card" style="max-width:480px;">
            <div class="modal-head">
                <h3 style="font-size:16px; font-weight:800;"><i class="fa-solid fa-floppy-disk"></i> Save Conversation with Timestamp</h3>
                <button class="clean-btn" onclick="closeSaveModal()"><i class="fa-solid fa-xmark"></i></button>
            </div>
            <div style="padding:20px; display:flex; flex-direction:column; gap:12px;">
                <label style="font-size:13px; font-weight:600;">Conversation Title / Patient / Desk Name:</label>
                <input type="text" id="convNameInput" value="Hospital_Desk_Session"
                       style="padding:10px 12px; border:1px solid var(--border-strong); border-radius:9px; font-size:14px;"
                       oninput="updateFilenamePreview()">
                <div style="font-size:12px; color:var(--text-muted); background:var(--bg-subtle); padding:9px 12px; border-radius:8px; border:1px solid var(--border);">
                    Will be saved as: <strong id="filenamePreview" style="color:var(--teal);"></strong>
                </div>
                <div style="display:flex; justify-content:flex-end; gap:8px; margin-top:4px;">
                    <button class="clean-btn" onclick="closeSaveModal()">Cancel</button>
                    <button class="speak-primary-btn" onclick="confirmSaveConversation()">
                        <i class="fa-solid fa-download"></i> Save &amp; Download
                    </button>
                </div>
            </div>
        </div>
    </div>

    <!-- MODAL 3: View Saved Conversations History -->
    <div class="modal-bg" id="historyModal" onclick="if(event.target.id==='historyModal') closeHistoryModal()">
        <div class="modal-card" style="max-width:760px;">
            <div class="modal-head">
                <h3 style="font-size:16px; font-weight:800;"><i class="fa-solid fa-clock-rotate-left"></i> Saved Conversations History</h3>
                <button class="clean-btn" onclick="closeHistoryModal()"><i class="fa-solid fa-xmark"></i> Close</button>
            </div>
            <div style="padding:18px 22px; overflow-y:auto; display:flex; flex-direction:column; gap:12px;" id="savedHistoryList">
                Loading saved conversations...
            </div>
        </div>
    </div>

    <script>
        // Complete 35-Sign Visual Reference Library (Real ISL GIFs + Annotated Hand Pose Images + Possible Sentences)
        const SIGN_LIBRARY = [
            { sign: "GOOD", title: "OKAY / GOOD", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/good_fine.gif", poseImg: "/static/sign_media/poses/GOOD.png", aliases: ["okay", "ok", "fine", "alright", "good", "well"], desc: "Make a gentle fist and point your THUMB straight UP at chest level.", sentences: "Possible: 'I am doing good.' · 'Yes, that is fine.'" },
            { sign: "YES", title: "YES", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/YES.png", aliases: ["yes", "yeah", "agree", "confirm", "correct"], desc: "Close your hand into an upright CLOSED FIST (all 5 fingers curled) near shoulder height.", sentences: "Possible: 'Yes, please.' · 'Yes, that is fine.'" },
            { sign: "NO", title: "NO", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/NO.png", aliases: ["no", "nope", "not", "refuse"], desc: "Extend ONLY index & middle fingers and pinch/snap their tips against your thumb (ring & pinky curled).", sentences: "Possible: 'No, thank you.' · 'No, please stop.'" },
            { sign: "TODAY", title: "TODAY / NOW", cat: "basic", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/TODAY.png", aliases: ["today", "now", "right now", "currently"], desc: "Show 'Y' shape (thumb + pinky extended) on both hands near lower chest, or both flat palms downward.", sentences: "Possible: 'I am sick today.' · 'I have a fever today.'" },
            { sign: "TOMORROW", title: "TOMORROW", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/tomorrow.gif", poseImg: "/static/sign_media/poses/TOMORROW.png", aliases: ["tomorrow", "next day", "later"], desc: "Make a fist with thumb extended straight outward/forward beside your cheek.", sentences: "Possible: 'We will meet tomorrow.' · 'I will visit the hospital tomorrow.'" },
            { sign: "WHERE", title: "WHERE", cat: "basic", hands: "2-Hand", gif: "/static/sign_media/gifs/where.gif", poseImg: "/static/sign_media/poses/WHERE.png", aliases: ["where", "location", "place", "find"], desc: "Raise BOTH open hands side-by-side at chest level with palms facing UPWARD.", sentences: "Possible: 'Where are you?' · 'Where is the police station?' · 'Where is the bus station?'" },
            { sign: "WHAT", title: "WHAT", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/what.gif", poseImg: "/static/sign_media/poses/WHAT.png", aliases: ["what", "which", "pardon"], desc: "Hold ONE open hand out to the side at chest level with palm facing UPWARD (horizontally).", sentences: "Possible: 'What is your name?' · 'What are you doing?'" },
            { sign: "WHEN", title: "WHEN", cat: "basic", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/WHEN.png", aliases: ["when", "time"], desc: "Extend ONLY both index fingers and touch their FINGERTIPS together horizontally.", sentences: "Possible: 'When will you come?' · 'When will the bus arrive?'" },
            { sign: "WHY", title: "WHY", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/WHY.png", aliases: ["why", "reason"], desc: "Form a 'Y' handshape (ONLY thumb and pinky extended) near your temple/upper chest.", sentences: "Possible: 'Why are you doing that?'" },
            { sign: "HOW", title: "HOW", cat: "basic", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/HOW.png", aliases: ["how", "way"], desc: "Hold both curved/cupped hands side-by-side at chest level (pinky curled) facing upward.", sentences: "Possible: 'How are you?'" },
            { sign: "YOU", title: "YOU", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/YOU.png", aliases: ["you", "your"], desc: "Point ONLY your index finger straight FORWARD directly at the camera lens.", sentences: "Possible: 'Where are you?' · 'How are you?' · 'Are you the doctor?'" },
            { sign: "I", title: "I / ME", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/I.png", aliases: ["i", "me", "my", "myself"], desc: "Point ONLY your index finger INWARD across/toward the center of your chest.", sentences: "Possible: 'I am feeling sick.' · 'I need help.' · 'I have a high fever.'" },
            { sign: "NAME", title: "NAME", cat: "basic", hands: "2-Hand", gif: "/static/sign_media/gifs/name_what.gif", poseImg: "/static/sign_media/poses/NAME.png", aliases: ["name", "called"], desc: "Extend index & middle fingers on BOTH hands and bring/tap them together at chest.", sentences: "Possible: 'What is your name?' · 'My name is...'" },
            { sign: "NICE", title: "NICE / WELCOME", cat: "basic", hands: "2-Hand", gif: "/static/sign_media/gifs/nice_meet.gif", poseImg: "/static/sign_media/poses/NICE.png", aliases: ["nice", "welcome", "glad"], desc: "Hold left palm flat upward and place/slide flat right palm over left palm.", sentences: "Possible: 'Nice to meet you.'" },
            { sign: "MEET", title: "MEET", cat: "basic", hands: "2-Hand", gif: "/static/sign_media/gifs/nice_meet.gif", poseImg: "/static/sign_media/poses/MEET.png", aliases: ["meet", "meeting", "see you"], desc: "Hold BOTH index fingers straight UPRIGHT vertically side-by-side at chest center.", sentences: "Possible: 'Nice to meet you.' · 'We will meet tomorrow.'" },
            { sign: "STOP", title: "WAIT / STOP", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/wait_stop.gif", poseImg: "/static/sign_media/poses/STOP.png", aliases: ["wait", "stop", "hold on", "halt", "pause"], desc: "Hold ONE flat open palm vertically UPRIGHT (all 5 fingers straight UP to ceiling facing camera).", sentences: "Possible: 'Please stop.' · 'No, please stop.'" },
            { sign: "THANK YOU", title: "THANK YOU", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/THANK_YOU.png", aliases: ["thank", "thanks", "thank you", "grateful"], desc: "Hold flat open hand near chin/mouth angled forward away from face.", sentences: "Possible: 'Thank you very much.' · 'Thank you, doctor.'" },
            { sign: "PLEASE", title: "PLEASE / SORRY", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/please_sorry.gif", poseImg: "/static/sign_media/poses/PLEASE.png", aliases: ["please", "sorry", "kindly", "excuse"], desc: "Place ONE flat open palm upright directly over the CENTER of your chest.", sentences: "Possible: 'Could you please help me?' · 'Water, please.'" },
            { sign: "HAPPY", title: "HAPPY", cat: "basic", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/HAPPY.png", aliases: ["happy", "glad", "smile"], desc: "Place BOTH flat open palms upright side-by-side on your chest.", sentences: "Possible: 'I am feeling happy.'" },
            { sign: "BAD", title: "BAD / WRONG", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/bad_no.gif", poseImg: "/static/sign_media/poses/BAD.png", aliases: ["bad", "wrong", "not good"], desc: "Make a fist and point your THUMB straight DOWN at chest level.", sentences: "Possible: 'Something is wrong.'" },
            { sign: "WANT", title: "WANT", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/WANT.png", aliases: ["want", "desire", "wish"], desc: "Hold curved/claw fist palm upward at lower chest level (thumb curled in, wrist low).", sentences: "Possible: 'I want some water, please.' · 'I would like some food.'" },
            { sign: "NEED", title: "NEED", cat: "basic", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/NEED.png", aliases: ["need", "must", "required"], desc: "Bend ONLY your index finger into a sharp HOOK (question mark) at chest level.", sentences: "Possible: 'I need help.' · 'I need a doctor.' · 'I need my medicine.'" },
            { sign: "WATER", title: "WATER", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/water.gif", poseImg: "/static/sign_media/poses/WATER.png", aliases: ["water", "drink", "thirsty"], desc: "Raise 3 middle fingers straight UP ('W' shape: Index, Middle, Ring; Thumb & Pinky down) beside chin.", sentences: "Possible: 'I need drinking water.' · 'Where can I find drinking water?'" },
            { sign: "FOOD", title: "FOOD / EAT", cat: "basic", hands: "1-Hand", gif: "/static/sign_media/gifs/food.gif", poseImg: "/static/sign_media/poses/FOOD.png", aliases: ["food", "eat", "meal", "hungry"], desc: "Pinch ALL 5 fingertips tightly together pointing up beside your mouth.", sentences: "Possible: 'I would like some food.' · 'Where can I find food?'" },
            { sign: "HELP", title: "HELP", cat: "medical", hands: "2-Hand", gif: "/static/sign_media/gifs/help.gif", poseImg: "/static/sign_media/poses/HELP.png", aliases: ["help", "assist", "support"], desc: "Hold ONE palm open flat horizontally and rest your OTHER closed fist firmly on top.", sentences: "Possible: 'Please help me!' · 'Doctor, please help me.' · 'I need help.'" },
            { sign: "HOSPITAL", title: "HOSPITAL / CLINIC", cat: "medical", hands: "2-Hand", gif: "/static/sign_media/gifs/hospital.gif", poseImg: "/static/sign_media/poses/HOSPITAL.png", aliases: ["hospital", "clinic", "ward", "room"], desc: "Cross BOTH extended index fingers at middle knuckles to form a '+' plus sign.", sentences: "Possible: 'Where is the nearest hospital?' · 'I will visit the hospital tomorrow.'" },
            { sign: "DOCTOR", title: "DOCTOR", cat: "medical", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/DOCTOR.png", aliases: ["doctor", "physician", "nurse"], desc: "Hold left palm flat up and tap two fingers of right hand onto inner left wrist (pulse).", sentences: "Possible: 'I need to see a doctor.' · 'Where can I find a doctor?'" },
            { sign: "EMERGENCY", title: "EMERGENCY", cat: "medical", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/EMERGENCY.png", aliases: ["emergency", "urgent", "critical"], desc: "Raise BOTH closed fists HIGH near shoulder / head height.", sentences: "Possible: 'Emergency! Please help me!'" },
            { sign: "SICK", title: "SICK / UNWELL", cat: "medical", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/SICK.png", aliases: ["sick", "ill", "unwell", "problem"], desc: "Touch index/middle fingertips directly to your FOREHEAD / TEMPLE (above eye line).", sentences: "Possible: 'I am feeling sick.' · 'I am sick today.'" },
            { sign: "FEVER", title: "FEVER", cat: "medical", hands: "1-Hand", gif: "", poseImg: "/static/sign_media/poses/FEVER.png", aliases: ["fever", "temperature", "hot"], desc: "Place open flat hand HORIZONTALLY across your FOREHEAD.", sentences: "Possible: 'I have a high fever.' · 'I have a fever today.'" },
            { sign: "PAIN", title: "PAIN / HURT", cat: "medical", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/PAIN.png", aliases: ["pain", "hurt", "ache"], desc: "Point BOTH extended index fingers inward toward each other horizontally at chest.", sentences: "Possible: 'I am experiencing severe pain.' · 'I am in pain.'" },
            { sign: "TIRED", title: "TIRED / REST", cat: "medical", hands: "2-Hand", gif: "/static/sign_media/gifs/tired.gif", poseImg: "/static/sign_media/poses/TIRED.png", aliases: ["tired", "rest", "weak", "exhausted"], desc: "Drop BOTH open flat palms downward/inward at lower chest.", sentences: "Possible: 'I am feeling very tired.'" },
            { sign: "MEDICINE", title: "MEDICINE / TABLET", cat: "medical", hands: "2-Hand", gif: "", poseImg: "/static/sign_media/poses/MEDICINE.png", aliases: ["medicine", "tablet", "pill", "pills", "drug"], desc: "Hold left palm flat up and press right thumb down onto center of left palm.", sentences: "Possible: 'I need my medicine.' · 'Medicine, please.'" },
            { sign: "POLICE", title: "POLICE STATION", cat: "police", hands: "1-Hand", gif: "/static/sign_media/gifs/police.gif", poseImg: "/static/sign_media/poses/POLICE.png", aliases: ["police", "cop", "officer", "station", "security", "report"], desc: "Place ONE open flat palm across chest onto your OPPOSITE shoulder badge spot.", sentences: "Possible: 'Where is the police station?' · 'Please call the police!' · 'I need police assistance.'" },
            { sign: "BUS", title: "BUS / TRANSIT", cat: "bus", hands: "2-Hand", gif: "/static/sign_media/gifs/bus_traffic.gif", poseImg: "/static/sign_media/poses/BUS.png", aliases: ["bus", "station", "stop", "ticket", "stand", "transport", "travel"], desc: "Hold BOTH closed fists wide at MID-CHEST level like gripping a steering wheel.", sentences: "Possible: 'Where is the bus station?' · 'When will the bus arrive?'" }
        ];

        const QUICK_REPLY_SIGNS = ["GOOD", "YES", "NO", "STOP", "TODAY", "WHERE", "WHAT", "DOCTOR", "MEDICINE", "POLICE", "BUS", "WATER", "HELP"];

        let activeGuideItem = null;
        let currentMediaMode = "gif";
        let currentDictFilter = "all";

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

            if (!q) { initQuickChips(); return; }

            const matches = SIGN_LIBRARY.filter(item =>
                item.sign.toLowerCase().includes(q) ||
                item.title.toLowerCase().includes(q) ||
                item.aliases.some(a => a.includes(q))
            ).slice(0, 8);

            if (matches.length === 0) {
                chipsBox.innerHTML = `<span style="font-size:12px; color:var(--text-muted);">No matching sign found. Try: today, okay, where, what, police, bus, medicine, wait.</span>`;
                return;
            }

            chipsBox.innerHTML = matches.map(item =>
                `<button class="quick-chip" id="qchip_${item.sign.replace(' ','_')}" onclick="selectReplySign('${item.sign}')">${item.title}</button>`
            ).join('');

            const exact = matches.find(m => m.sign.toLowerCase() === q || m.aliases.includes(q));
            if (exact) selectReplySign(exact.sign);
        }

        function switchGuideMedia(mode) {
            if (!activeGuideItem) return;
            currentMediaMode = mode;
            const img = document.getElementById('guideImgPreview');
            img.src = (mode === 'gif' && activeGuideItem.gif) ? activeGuideItem.gif : activeGuideItem.poseImg;
            document.getElementById('tabMediaGif').classList.toggle('active', mode === 'gif');
            document.getElementById('tabMediaPose').classList.toggle('active', mode === 'pose');
        }

        async function selectReplySign(signName) {
            const item = SIGN_LIBRARY.find(x => x.sign === signName);
            if (!item) return;
            activeGuideItem = item;

            const hasGif = !!item.gif;
            currentMediaMode = "pose";
            document.getElementById('guideImgPreview').src = item.poseImg;
            document.getElementById('guideMediaTabs').style.display = hasGif ? 'flex' : 'none';
            document.getElementById('tabMediaGif').classList.toggle('active', false);
            document.getElementById('tabMediaPose').classList.toggle('active', true);

            document.getElementById('guideSignTitle').innerText = item.title;
            document.getElementById('guideHandBadge').innerText = `${item.hands} Sign`;
            document.getElementById('guideStepsText').innerText = item.desc;
            document.getElementById('guideSentencesBox').innerHTML = `<strong>Examples:</strong> ${item.sentences.replace('Possible: ', '')}`;
            document.getElementById('guidedReplyCard').classList.add('active');
            document.getElementById('guidedReplyCard').classList.remove('verified');
            document.getElementById('guideVerifyStatus').innerHTML = `<i class="fa-solid fa-camera"></i> Show this sign to the Deaf person (or hold on camera to verify)`;
            document.getElementById('clearSearchBtn').style.display = 'block';

            document.querySelectorAll('.quick-chip').forEach(el => el.classList.remove('selected'));
            const chip = document.getElementById(`qchip_${item.sign.replace(' ','_')}`);
            if (chip) chip.classList.add('selected');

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
            document.getElementById('mlDescText').innerText = data.active_model_desc || '';
            document.getElementById('otherModelName').innerText = (data.active_model === 'Random Forest') ? 'SVM (RBF)' : 'Random Forest';

            const activeSign = (data.current_holding_sign && data.current_holding_sign !== 'IDLE')
                ? data.current_holding_sign : (data.active_pred_sign || 'IDLE');
            document.getElementById('activeSignText').innerText = activeSign;
            document.getElementById('confText').innerText = `${data.confidence || 0}% confidence`;

            const handLabel = (data.has_left_hand && data.has_right_hand) ? "Two Hands Active" :
                              (data.has_left_hand ? "Left Hand Active" :
                              (data.has_right_hand ? "Right Hand Active" : "No Hands in Frame"));
            document.getElementById('handsTag').innerText = handLabel;

            // Hold / Cooldown / Motion Gate Bar
            const holdRow = document.getElementById('holdRow');
            const holdLabel = document.getElementById('holdLabelText');
            const holdBar = document.getElementById('holdBar');
            const holdPctEl = document.getElementById('holdPct');

            if (data.in_cooldown) {
                holdRow.classList.add('cooldown-state');
                holdLabel.innerText = `Committed! Next sign ready in ${data.cooldown_remaining}s (Change hands)`;
                const cdPct = Math.min(100, Math.round(((data.cooldown_remaining || 0) / 1.2) * 100));
                holdBar.style.width = `${cdPct}%`;
                holdPctEl.innerText = `${data.cooldown_remaining}s`;
                holdPctEl.style.color = '#B45309';
            } else if (data.is_moving) {
                holdRow.classList.remove('cooldown-state');
                holdLabel.innerText = "Hand moving — hold hand still to lock sign";
                holdBar.style.width = "0%";
                holdPctEl.innerText = "WAIT";
                holdPctEl.style.color = '#64748B';
            } else {
                holdRow.classList.remove('cooldown-state');
                holdLabel.innerText = "Hold steady (0.85s) until 100% green";
                holdBar.style.width = `${data.hold_pct || 0}%`;
                holdPctEl.innerText = `${data.hold_pct || 0}%`;
                holdPctEl.style.color = '#15803D';
            }

            // Live Top-3 ML Probabilities
            const mlBars = document.getElementById('mlTop3Bars');
            if (data.top5 && data.top5.length > 0) {
                mlBars.innerHTML = data.top5.slice(0, 3).map(item => {
                    const pct = Math.round(item.prob * 100);
                    return `<div class="ml-bar-item">
                        <div style="display:flex; justify-content:space-between; font-weight:700;">
                            <span>${item.sign}</span><span style="color:var(--blue);">${pct}%</span>
                        </div>
                        <div class="ml-bar-track"><div class="ml-bar-fill" style="width:${pct}%;"></div></div>
                    </div>`;
                }).join('');
            } else {
                mlBars.innerHTML = `<div class="ml-bar-item" style="grid-column:1 / -1;"><span style="color:var(--text-muted);">Show hand gesture to see real-time ${data.active_model} probabilities</span></div>`;
            }

            // Mode UI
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

            // Reply Guide Live Verification
            if (activeGuideItem && data.reply_guide && data.reply_guide.sign === activeGuideItem.sign && data.reply_guide.matched) {
                document.getElementById('guidedReplyCard').classList.add('verified');
                document.getElementById('guideVerifyStatus').innerHTML = `<i class="fa-solid fa-circle-check"></i> Verified on Camera! You signed ${activeGuideItem.title} accurately.`;
            }

            // Gloss Sequence Chips
            const glossList = document.getElementById('glossList');
            if (data.gloss_sequence && data.gloss_sequence.length > 0) {
                glossList.innerHTML = data.gloss_sequence.map((g, i) =>
                    `<span class="gloss-chip">${g}</span>` + (i < data.gloss_sequence.length - 1 ? `<i class="fa-solid fa-arrow-right" style="font-size:11px; color:var(--text-muted);"></i>` : '')
                ).join('');
            } else {
                glossList.innerHTML = `<span style="color:var(--text-muted); font-size:13px;">Ready — hold a sign steady in front of the camera.</span>`;
            }

            // Translated Output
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

            // Voice Captions
            document.getElementById('hearingCaption').innerText = `"${data.hearing_text}"`;
            const micBtn = document.getElementById('micBtn');
            micBtn.classList.toggle('recording', !!data.is_listening);
            document.getElementById('micBtnText').innerText = data.is_listening ? "Listening..." : "Press to Speak";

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
            await fetch('/api/set_mode', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ mode: targetMode })
            });
            if (targetMode === 'TUTOR') clearReplyGuide();
        }
        async function setLanguage(lang) {
            await fetch('/api/set_language', {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ lang })
            });
        }
        let activeSpeechAudio = null;
        function speakBrowserFallback(text, bcp47, labelEl) {
            try {
                if (!('speechSynthesis' in window)) {
                    if (labelEl) labelEl.innerText = "Speak Aloud";
                    return;
                }
                window.speechSynthesis.cancel();
                const u = new SpeechSynthesisUtterance(text);
                u.lang = bcp47 || 'en-IN';
                const voices = window.speechSynthesis.getVoices();
                const match = voices.find(v => v.lang && v.lang.toLowerCase().startsWith((bcp47 || 'en').slice(0, 2).toLowerCase()));
                if (match) u.voice = match;
                u.onend = () => { if (labelEl) labelEl.innerText = "Speak Aloud"; };
                u.onerror = () => { if (labelEl) labelEl.innerText = "Speak Aloud"; };
                window.speechSynthesis.speak(u);
            } catch (e) {
                if (labelEl) labelEl.innerText = "Speak Aloud";
            }
        }
        async function speakNow() {
            const labelEl = document.getElementById('speakAloudLabel');
            if (labelEl) labelEl.innerText = "Speaking...";
            try {
                const res = await fetch('/api/speak', { method: 'POST' });
                const d = await res.json();
                const text = d.text || document.getElementById('englishSentence').innerText.replace(/^"|"$/g, '');
                const gttsLang = d.gtts_lang || 'en';
                const bcp47 = d.bcp47 || 'en-IN';

                if (activeSpeechAudio) {
                    activeSpeechAudio.pause();
                    activeSpeechAudio = null;
                }
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();

                const audioUrl = `/api/tts_audio?lang=${encodeURIComponent(gttsLang)}&text=${encodeURIComponent(text)}&t=${Date.now()}`;
                const audio = new Audio(audioUrl);
                activeSpeechAudio = audio;
                audio.onended = () => { if (labelEl) labelEl.innerText = "Speak Aloud"; };
                audio.onerror = () => speakBrowserFallback(text, bcp47, labelEl);
                await audio.play().catch(() => speakBrowserFallback(text, bcp47, labelEl));
            } catch (err) {
                const txt = document.getElementById('englishSentence').innerText.replace(/^"|"$/g, '');
                speakBrowserFallback(txt, 'en-IN', labelEl);
            }
        }
        async function startVoiceReply() { await fetch('/api/listen', { method: 'POST' }); }
        async function undoSign() { await fetch('/api/undo', { method: 'POST' }); }
        async function clearSigns() { await fetch('/api/clear', { method: 'POST' }); }
        async function toggleModel() { await fetch('/api/toggle_model', { method: 'POST' }); }
        async function toggleSkeleton() {
            const res = await fetch('/api/toggle_landmarks', { method: 'POST' });
            const d = await res.json();
            document.getElementById('skelText').innerText = `Skeleton: ${d.landmarks ? 'ON' : 'OFF'}`;
        }

        // Visual Sign Picture Dictionary Modal
        function openDictionary() {
            renderDictionaryCards();
            document.getElementById('dictModal').style.display = 'flex';
        }
        function closeDictionary() { document.getElementById('dictModal').style.display = 'none'; }
        function filterDict(cat, btn) {
            currentDictFilter = cat;
            document.querySelectorAll('#dictFilterRow .filter-btn').forEach(b => b.classList.remove('active'));
            if (btn) btn.classList.add('active');
            renderDictionaryCards();
        }
        function renderDictionaryCards() {
            const grid = document.getElementById('dictGrid');
            if (currentDictFilter === 'chart') {
                grid.style.gridTemplateColumns = '1fr';
                grid.innerHTML = `<div style="text-align:center; padding:8px;">
                    <img src="/static/sign_media/isl_alphabet_chart.png" style="max-width:100%; border-radius:10px; border:1px solid var(--border);" alt="ISL A-Z Alphabet & Numeric Chart">
                    <p style="margin-top:8px; font-size:13px; color:var(--text-muted);">Indian Sign Language (ISL) Reference Chart for Numbers (1–9) &amp; Alphabets (A–Z)</p>
                </div>`;
                return;
            }
            grid.style.gridTemplateColumns = 'repeat(auto-fill, minmax(275px, 1fr))';
            const q = (document.getElementById('dictModalSearch').value || '').trim().toLowerCase();
            const items = SIGN_LIBRARY.filter(item => {
                const catOk = currentDictFilter === 'all' || item.cat === currentDictFilter;
                const qOk = !q || item.sign.toLowerCase().includes(q) || item.title.toLowerCase().includes(q) || item.aliases.some(a => a.includes(q));
                return catOk && qOk;
            });
            grid.innerHTML = items.map(s => {
                const imgUrl = s.poseImg || s.gif;
                return `<div class="dict-card" onclick="selectReplySign('${s.sign}'); closeDictionary(); switchMode('TRANSLATE');">
                    <img class="dict-card-img" src="${imgUrl}" alt="${s.title}">
                    <div class="dict-card-body">
                        <span class="dict-cat-tag">${s.hands} · ${s.cat.toUpperCase()}</span>
                        <div class="dict-title">${s.title}</div>
                        <div class="dict-how">${s.desc}</div>
                        <div class="dict-sentence">${s.sentences}</div>
                    </div>
                </div>`;
            }).join('');
        }

        // Custom-Named Conversation Save Modal
        function openSaveModal() {
            updateFilenamePreview();
            document.getElementById('saveModal').style.display = 'flex';
        }
        function closeSaveModal() { document.getElementById('saveModal').style.display = 'none'; }
        function updateFilenamePreview() {
            const raw = (document.getElementById('convNameInput').value || 'Conversation').trim().replace(/[^A-Za-z0-9_\\- ]+/g, '').replace(/\\s+/g, '_') || 'Conversation';
            const now = new Date();
            const pad = n => String(n).padStart(2, '0');
            const ts = `${now.getFullYear()}-${pad(now.getMonth()+1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}`;
            document.getElementById('filenamePreview').innerText = `${raw}_${ts}.txt`;
        }
        async function confirmSaveConversation() {
            const name = document.getElementById('convNameInput').value || 'Conversation';
            closeSaveModal();
            window.location.href = `/api/save_named_log?name=${encodeURIComponent(name)}`;
        }

        // Saved History Viewer Modal
        async function openHistoryModal() {
            document.getElementById('historyModal').style.display = 'flex';
            const listBox = document.getElementById('savedHistoryList');
            listBox.innerHTML = 'Loading saved conversations...';
            const res = await fetch('/api/list_saved_logs');
            const files = await res.json();
            if (!files || files.length === 0) {
                listBox.innerHTML = `<div style="padding:20px; text-align:center; color:var(--text-muted);">No saved conversations yet. Click <strong>Save Conversation</strong> to save one with a custom name &amp; timestamp!</div>`;
                return;
            }
            listBox.innerHTML = files.map(f => `
                <div style="border:1px solid var(--border); border-radius:10px; padding:12px 14px; background:var(--bg-subtle);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <strong style="font-size:13.5px; color:var(--teal);">${f.filename}</strong>
                        <a class="clean-btn" style="padding:3px 9px; font-size:11.5px; text-decoration:none;" href="/api/download_saved?file=${encodeURIComponent(f.filename)}">Download</a>
                    </div>
                    <pre style="white-space:pre-wrap; font-family:monospace; font-size:11.5px; color:var(--text-body); background:#FFFFFF; padding:9px; border-radius:7px; border:1px solid var(--border);">${f.content}</pre>
                </div>
            `).join('');
        }
        function closeHistoryModal() { document.getElementById('historyModal').style.display = 'none'; }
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


@lru_cache(maxsize=256)
def _synthesize_gtts_mp3(text: str, lang_code: str) -> bytes:
    from gtts import gTTS
    buf = io.BytesIO()
    tts = gTTS(text=text, lang=lang_code)
    tts.write_to_fp(buf)
    return buf.getvalue()


@app.route('/api/tts_audio')
def api_tts_audio():
    text = (request.args.get("text") or "").strip()
    lang_code = (request.args.get("lang") or "en").strip().lower()
    if lang_code not in ("en", "hi", "te", "ta"):
        lang_code = "en"
    if not text:
        return "No text", 400
    try:
        audio_bytes = _synthesize_gtts_mp3(text, lang_code)
        return send_file(io.BytesIO(audio_bytes), mimetype="audio/mpeg", download_name="speech.mp3")
    except Exception as ex:
        return str(ex), 500


@app.route('/api/speak', methods=['POST'])
def api_speak():
    payload = {"text": "Ready. Begin signing.", "lang": "ENGLISH", "bcp47": "en-IN", "gtts_lang": "en"}
    if dashboard:
        payload = dashboard.speak_current(play_local_tts=False)
    return jsonify({"status": "ok", **payload})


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


@app.route('/api/save_named_log')
def api_save_named_log():
    name = request.args.get("name", "Conversation")
    if dashboard:
        saved_path = os.path.abspath(dashboard.save_named_conversation(name))
        if os.path.exists(saved_path):
            return send_file(saved_path, as_attachment=True, download_name=os.path.basename(saved_path))
    return "Unable to save conversation", 500


@app.route('/api/list_saved_logs')
def api_list_saved_logs():
    if dashboard:
        return jsonify(dashboard.list_saved_conversations())
    return jsonify([])


@app.route('/api/download_saved')
def api_download_saved():
    fname = os.path.basename(request.args.get("file", ""))
    full = os.path.abspath(os.path.join("saved_conversations", fname))
    if fname and os.path.exists(full):
        return send_file(full, as_attachment=True, download_name=fname)
    return "File not found", 404


def launch_web_studio(port=5000):
    global dashboard, is_running
    dashboard = SignBridgeDashboard()

    threading.Thread(target=camera_stream_worker, daemon=True).start()

    def open_browser():
        time.sleep(1.4)
        webbrowser.open(f"http://127.0.0.1:{port}")

    threading.Thread(target=open_browser, daemon=True).start()

    print("\n" + "=" * 70)
    print("  SignBridge v4.4: Two-Way ISL Communication App Online")
    print(f"  Live URL: http://127.0.0.1:{port}")
    print("=" * 70 + "\n")

    try:
        app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
    finally:
        is_running = False


if __name__ == "__main__":
    launch_web_studio()
