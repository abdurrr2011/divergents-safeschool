"""
SafeSchool — config.py
======================
Все настройки в одном месте.

Author: Abdurakhman
School: Divergents Leadership School
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── NVR — видеорегистраторы ───────────────────────────────
# Заполни данные от Ержан ага!
NVR = {
    "devices": [
        {
            "name": "UNV #1 (школа)",
            "ip": "192.168.1.100",
            "login": "admin",
            "password": "CHANGEME",       # ← сюда пароль
            "port": 554,
            "max_channels": 16,           # пробуем каналы 1-16
        },
        {
            "name": "UNV #2 (улица/общага)",
            "ip": "192.168.1.30",
            "login": "admin",
            "password": "CHANGEME",       # ← сюда пароль
            "port": 554,
            "max_channels": 16,
        },
    ],
    # Формат RTSP для UNV:
    # rtsp://login:password@ip:port/cam/realmonitor?channel=1&subtype=0
    # subtype: 0 = HD, 1 = SD (SD быстрее, HD качественнее)
    "subtype": 1,                        # 1 = SD — быстрее для нескольких камер
    "reconnect_seconds": 10,             # переподключение через N секунд если отвалилось
}

# ── Камера (для тестов на веб-камере) ─────────────────────
CAMERA = {
    "source": 0,           # 0 = веб-камера, "rtsp://..." = одна камера
    "width": 1280,
    "height": 720,
    "mirror": True,        # зеркально (только для веб-камеры)
}

# ── YOLO — поиск людей в кадре ─────────────────────────
YOLO = {
    "model": "yolov8n.pt", # nano = быстрая, s = баланс, m = точнее
    "confidence": 0.5,     # минимальная уверенность (0.0 — 1.0)
    "classes": [0],        # 0 = person (только люди)
}

# ── InsightFace — распознавание лиц ────────────────────
FACE = {
    "model": "buffalo_l",  # скачивается при первом запуске (~200MB)
    "tolerance": 0.65,     # 0.3 = строже, 0.7 = мягче
    "photos_dir": os.path.join(BASE_DIR, "data", "students_photos"),
    "encodings_file": os.path.join(BASE_DIR, "data", "face_encodings.pkl"),
}

# ── База данных ────────────────────────────────────────
DATABASE = {
    "path": os.path.join(BASE_DIR, "data", "safeschool.db"),
}

# ── Интерфейс ──────────────────────────────────────────
UI = {
    "window_name": "SafeSchool v1",
    "colors": {
        "person_box": (255, 200, 0),      # жёлтая рамка YOLO Person
        "known": (0, 255, 0),             # зелёный = распознан
        "unknown": (0, 0, 255),           # красный = Unknown
    },
}

# ── Школа ──────────────────────────────────────────────
SCHOOL = {
    "name": "Divergents Leadership School",
    "city": "Ust-Kamenogorsk",
    "version": "1.0.0",
}


def ensure_directories():
    """Создать нужные папки если их нет."""
    for path in [
        os.path.join(BASE_DIR, "data"),
        os.path.join(BASE_DIR, "data", "students_photos"),
        os.path.join(BASE_DIR, "logs"),
        os.path.join(BASE_DIR, "screenshots"),
    ]:
        os.makedirs(path, exist_ok=True)
