# SafeSchool

Face recognition access control system for **Divergents Leadership School**.

## Overview

SafeSchool monitors school passages using a single camera with real-time face recognition. When a person passes through, the system identifies them and sends a notification to the security guard via Telegram. Unknown persons trigger an immediate alert.

## Architecture

```
Camera --> Face Detection (InsightFace) --> Face Recognition (ArcFace)
              |                                      |
              v                                      v
         Zone Checker (which passage?)         Database (SQLite)
              |                                      |
              v                                      v
         Alert System ----------------------> Telegram Bot
```

A single camera covers two passages simultaneously. The frame is divided horizontally — the Y-coordinate of the detected face determines which passage was used.

## Tech Stack

| Component | Technology |
|---|---|
| Face Detection & Recognition | InsightFace (ArcFace, buffalo_l) |
| Computer Vision | OpenCV |
| Neural Network Runtime | ONNX Runtime |
| Database | SQLite |
| Notifications | Telegram Bot API (pyTelegramBotAPI) |
| Language | Python 3.10+ |

## Project Structure

```
safeschool/
├── main.py              # Application entry point
├── config.py            # Configuration (camera, telegram, recognition settings)
├── camera_manager.py    # Camera capture (webcam / RTSP)
├── face_detector.py     # Face detection using InsightFace
├── face_recognizer.py   # Face embedding comparison (who is it?)
├── zone_checker.py      # Passage determination (Y-coordinate based)
├── alert_system.py      # Alert formatting and database logging
├── notification.py      # Telegram notifications
├── database.py          # SQLite (students, incidents, access log)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add students

Place student photos in `data/students_photos/`. The filename becomes the student identifier:

```
data/students_photos/
├── abdu.jpg
├── ahmet.jpg
└── sana.jpg
```

One clear face photo per student. The system extracts a 512-dimensional face embedding automatically.

### 3. Configure

Edit `config.py`:

- **Telegram** — set `bot_token` and `chat_id`, set `enabled: True`
- **Recognition** — adjust `tolerance` (default `0.65`, lower = stricter)
- **Cooldowns** — student notifications every 5 min, unknown every 2 min
- **Camera** — `source: 0` for webcam, or RTSP URL for IP camera

### 4. Run

```bash
python main.py
```

| Key | Action |
|---|---|
| `Q` | Quit |
| `S` | Save screenshot |
| `I` | Print statistics |

## How Passage Detection Works

The camera frame is split by a horizontal line at `line_y_percent` (default 50%):

```
┌─────────────────────────────┐
│                             │
│      Passage 1 (Main)       │  face center_y < line  -->  Passage 1
│                             │
│─────────────────────────────│  ← division line (50%)
│                             │
│    Passage 2 (Secondary)    │  face center_y >= line  -->  Passage 2
│                             │
└─────────────────────────────┘
```

## License

Private project — not for public distribution.

## Author

**Abdurakhman Sagingaliev** — Divergents Leadership School, Ust-Kamenogorsk, Kazakhstan.
