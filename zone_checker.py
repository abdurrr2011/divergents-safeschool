"""
SafeSchool - Zone Checker
===========================
Одна камера снимает ДВА прохода.
Определяет через КАКОЙ проход прошёл человек (Проход 1 или Проход 2).

Автор: Абдурахман

Логика:
    Кадр делится горизонтальной линией на две зоны:
        - ВЫШЕ линии = Проход 1 (Главный проход)
        - НИЖЕ линии = Проход 2 (Второй проход)

    При обнаружении лица/движения:
    1. Определяем Y-координату лица/движения
    2. Сравниваем с линией разделения
    3. Если выше = Проход 1, ниже = Проход 2
"""

import os
import time
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ===================== РУССКИЙ ТЕКСТ В OPENCV =====================
_FONT_PATH = None
_FONT_SEARCH = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNSText.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
]
for _f in _FONT_SEARCH:
    if os.path.exists(_f):
        _FONT_PATH = _f
        break


def put_text(frame, text, pos, font_size=24, color=(255, 255, 255), bg_color=None):
    """Нарисовать текст с кириллицей на кадре OpenCV."""
    x, y = pos
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype(_FONT_PATH, font_size) if _FONT_PATH else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    if bg_color is not None:
        bbox = draw.textbbox((x, y), text, font=font)
        padding = 4
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding],
            fill=bg_color,
        )

    draw.text((x, y), text, font=font, fill=color)
    frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    frame[:] = frame_bgr


class ZoneChecker:
    """
    Определяет через какой проход прошёл человек.

    Одна камера → кадр делится на 2 зоны по Y-координате.
    """

    def __init__(self, passages_config=None, cooldowns_config=None):
        """
        Args:
            passages_config: Словарь из config.PASSAGES.
                {
                    "passage_1": {"name": "...", "line_y_percent": 50, ...},
                    "passage_2": {"name": "...", "line_y_percent": 50, ...},
                }
            cooldowns_config: Словарь из config.COOLDOWNS.
                {"student_seconds": 30, "unknown_seconds": 15}
        """
        # Настройки проходов
        self.passage_1 = (passages_config or {}).get("passage_1", {})
        self.passage_2 = (passages_config or {}).get("passage_2", {})

        self.passage_1_name = self.passage_1.get("name", "Главный проход")
        self.passage_2_name = self.passage_2.get("name", "Второй проход")

        # Линия разделения (в % от высоты кадра)
        self.line_y_percent = self.passage_1.get("line_y_percent", 50)

        # Кулдауны
        cooldowns = cooldowns_config or {}
        self.student_cooldown = cooldowns.get("student_seconds", 30)
        self.unknown_cooldown = cooldowns.get("unknown_seconds", 15)
        self.cooldowns = {}

        # Предыдущий кадр для детекции движения
        self.prev_frame_gray = None

        print(f"[OK] ZoneChecker готов ({self.passage_1_name} + {self.passage_2_name})")

    # =========================================================================
    # ОПРЕДЕЛЕНИЕ ПРОХОДА
    # =========================================================================

    def detect_passage(self, face_bbox=None, motion_center=None, frame_height=720):
        """
        Определить через какой проход прошёл человек.

        Приоритет: face_bbox (точнее) > motion_center.

        Args:
            face_bbox: Рамка лица [x1, y1, x2, y2] или None.
            motion_center: Центр движения (x, y) или None.
            frame_height: Высота кадра в пикселях.

        Returns:
            Словарь:
                - passage_id: "passage_1" или "passage_2"
                - passage_name: Название прохода
                - center_y: Y-координата (пиксели)
                - method: "face" или "motion"
        """
        center_y = None
        method = None

        # Приоритет: лицо (точнее чем движение)
        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox
            center_y = (y1 + y2) / 2
            method = "face"

        elif motion_center is not None:
            center_y = motion_center[1]
            method = "motion"

        if center_y is None:
            return {
                "passage_id": None,
                "passage_name": "Неизвестно",
                "center_y": None,
                "method": None,
            }

        # Линия разделения в пикселях
        line_y = frame_height * (self.line_y_percent / 100.0)

        # ВЫШЕ линии = Проход 1, НИЖЕ = Проход 2
        if center_y < line_y:
            passage_id = "passage_1"
            passage_name = self.passage_1_name
        else:
            passage_id = "passage_2"
            passage_name = self.passage_2_name

        return {
            "passage_id": passage_id,
            "passage_name": passage_name,
            "center_y": center_y,
            "method": method,
        }

    # =========================================================================
    # ГЛАВНАЯ ФУНКЦИЯ
    # =========================================================================

    def check(self, frame=None, face_result=None, face_bbox=None,
              camera_id="main"):
        """
        Главная функция проверки.

        Args:
            frame: Кадр с камеры (numpy.ndarray, BGR).
            face_result: Словарь от FaceRecognizer:
                {"name": str, "confidence": float, "is_known": bool}
            face_bbox: Рамка лица [x1, y1, x2, y2] или None.
            camera_id: Идентификатор камеры.

        Returns:
            Словарь:
                {
                    "alert": bool,
                    "level": str,       # "INFO" или "WARNING"
                    "passage_id": str,  # "passage_1" или "passage_2"
                    "passage_name": str,# "Главный проход" или "Второй проход"
                    "message": str,
                    "reason": str,
                    "photo": bool,
                }
        """
        now = datetime.now().strftime("%H:%M:%S")
        frame_height = frame.shape[0] if frame is not None else 720

        # ===== СЦЕНАРИЙ 1: ЛИЦО РАСПОЗНАНО (ученик) =====
        if face_result and face_result.get("is_known"):
            name = face_result["name"]

            # Кулдаун
            cooldown_key = f"{name}"
            if self._is_on_cooldown(cooldown_key):
                return {"alert": False, "reason": "COOLDOWN"}

            # Определяем проход по позиции лица
            passage = self.detect_passage(
                face_bbox=face_bbox,
                frame_height=frame_height,
            )

            self._set_cooldown(cooldown_key, self.student_cooldown)

            return {
                "alert": True,
                "level": "INFO",
                "passage_id": passage["passage_id"],
                "passage_name": passage["passage_name"],
                "photo": True,
                "message": (
                    f"Ученик: {name}\n"
                    f"Проход: {passage['passage_name']}\n"
                    f"Время: {now}"
                ),
                "reason": "STUDENT_RECOGNIZED",
            }

        # ===== СЦЕНАРИЙ 2: ЛИЦО НЕ РАСПОЗНАНО или ЛИЦА НЕТ =====
        if frame is not None:
            motion = self._detect_motion(frame)

            if motion["detected"]:
                # Кулдаун для неизвестных
                if self._is_on_cooldown("unknown"):
                    return {"alert": False, "reason": "COOLDOWN"}

                # Определяем проход по позиции движения
                passage = self.detect_passage(
                    motion_center=motion["center"],
                    frame_height=frame_height,
                )

                self._set_cooldown("unknown", self.unknown_cooldown)

                return {
                    "alert": True,
                    "level": "WARNING",
                    "passage_id": passage["passage_id"],
                    "passage_name": passage["passage_name"],
                    "photo": True,
                    "message": (
                        f"Кто-то прошёл!\n"
                        f"Лицо НЕ распознано\n"
                        f"Проход: {passage['passage_name']}\n"
                        f"Движение: {motion['amount']:.0f}%\n"
                        f"Время: {now}\n"
                        f"Охранник: проверить!"
                    ),
                    "reason": "UNKNOWN_PERSON",
                }

            return {"alert": False, "reason": "NO_MOTION"}

        return {"alert": False, "reason": "NO_DATA"}

    # =========================================================================
    # ДЕТЕКЦИЯ ДВИЖЕНИЯ
    # =========================================================================

    def _detect_motion(self, frame):
        """
        Детекция движения через сравнение кадров.

        Returns:
            {
                "detected": bool,
                "amount": float (0-100),
                "center": (cx, cy) or None,
            }
        """
        result = {"detected": False, "amount": 0.0, "center": None}

        if frame is None:
            return result

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame_gray is None:
            self.prev_frame_gray = gray
            return result

        diff = cv2.absdiff(self.prev_frame_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        total_area = 0
        best_area = 0
        best_rect = None
        frame_area = frame.shape[0] * frame.shape[1]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 800:
                continue
            total_area += area
            if area > best_area:
                best_area = area
                best_rect = cv2.boundingRect(contour)

        self.prev_frame_gray = gray

        if total_area == 0 or best_rect is None:
            return result

        x, y, w, h = best_rect
        cx, cy = x + w // 2, y + h // 2

        result["detected"] = True
        result["amount"] = min(100.0, (total_area / frame_area) * 100)
        result["center"] = (cx, cy)

        return result

    # =========================================================================
    # КУЛДАУНЫ
    # =========================================================================

    def _is_on_cooldown(self, key):
        if key not in self.cooldowns:
            return False
        elapsed = time.time() - self.cooldowns[key]
        limit = self.student_cooldown if key != "unknown" else self.unknown_cooldown
        return elapsed < limit

    def _set_cooldown(self, key, seconds):
        self.cooldowns[key] = time.time()

    def clear_all_cooldowns(self):
        self.cooldowns.clear()

    # =========================================================================
    # ОТРИСОВКА
    # =========================================================================

    def draw_overlay(self, frame, result):
        """
        Нарисовать зоны проходов и результат на кадре.

        Args:
            frame: Кадр (numpy.ndarray).
            result: Словарь от check().

        Returns:
            Кадр с наложенной информацией.
        """
        display = frame.copy()
        h, w = display.shape[:2]

        # Линия разделения проходов
        line_y = int(h * (self.line_y_percent / 100.0))

        # Полупрозрачные зоны
        overlay = display.copy()

        # Проход 1 (верх) — лёгкий зелёный
        cv2.rectangle(overlay, (0, 0), (w, line_y), (0, 100, 0), -1)
        # Проход 2 (низ) — лёгкий синий
        cv2.rectangle(overlay, (0, line_y), (w, h), (0, 0, 100), -1)

        cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)

        # Линия разделения
        cv2.line(display, (0, line_y), (w, line_y), (255, 255, 0), 2)

        # Названия проходов
        put_text(display, self.passage_1_name, (10, 5),
                 font_size=22, color=(0, 255, 0))
        put_text(display, self.passage_2_name, (10, line_y + 5),
                 font_size=22, color=(255, 200, 0))

        # Результат
        if result.get("alert"):
            level = result.get("level", "INFO")
            passage = result.get("passage_name", "")

            if level == "WARNING":
                text = f"[!] {passage}: {result.get('reason', '')}"
                bg = (0, 100, 180)
            else:
                text = f"[OK] {passage}: {result.get('reason', '')}"
                bg = (0, 100, 0)

            put_text(display, text, (10, h - 35),
                     font_size=22, color=(255, 255, 255), bg_color=bg)

        return display


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test():
    """
    Тестирование ZoneChecker.

    Запуск: python zone_checker.py
    """
    print("\n" + "=" * 60)
    print("SafeSchool - Zone Checker Test")
    print("Одна камера — два прохода")
    print("=" * 60 + "\n")

    # Конфигурация проходов (из config.py)
    passages = {
        "passage_1": {
            "name": "Главный проход",
            "line_y_percent": 50,
        },
        "passage_2": {
            "name": "Второй проход",
            "line_y_percent": 50,
        },
    }

    cooldowns = {
        "student_seconds": 30,
        "unknown_seconds": 15,
    }

    checker = ZoneChecker(passages, cooldowns)

    print("СЦЕНАРИИ:")
    print("   1. Ученик распознан — лицо в верхней половине (Проход 1)")
    print("   2. Ученик распознан — лицо в нижней половине (Проход 2)")
    print("   3. Тот же ученик — кулдаун (не спамит)")
    print("   4. Нет данных\n")

    # Сценарий 1: Лицо в верхней половине = Проход 1
    result = checker.check(
        face_result={"name": "Ахмет", "confidence": 0.92, "is_known": True},
        face_bbox=[100, 100, 300, 350],  # y=100-350, выше середины (720/2=360)
        camera_id="main",
    )
    print("Сценарий 1 (ученик, лицо сверху):")
    _print_result(result)

    # Сценарий 2: Лицо в нижней половине = Проход 2
    checker.clear_all_cooldowns()
    result = checker.check(
        face_result={"name": "Дина", "confidence": 0.88, "is_known": True},
        face_bbox=[200, 400, 400, 650],  # y=400-650, ниже середины
    )
    print("Сценарий 2 (ученик, лицо снизу):")
    _print_result(result)

    # Сценарий 3: Кулдаун
    result = checker.check(
        face_result={"name": "Дина", "confidence": 0.88, "is_known": True},
        face_bbox=[200, 400, 400, 650],
    )
    print("Сценарий 3 (кулдаун):")
    _print_result(result)

    # Сценарий 4: Нет данных
    checker.clear_all_cooldowns()
    result = checker.check()
    print("Сценарий 4 (нет данных):")
    _print_result(result)

    print("=" * 60)
    print("[OK] Тест завершён!\n")


def _print_result(result):
    if result.get("alert"):
        print(f"   [{result['level']}] {result['reason']}")
        print(f"   Проход: {result.get('passage_name', '?')}")
        print(f"   {result['message']}\n")
    else:
        print(f"   Тихо ({result['reason']})\n")


if __name__ == "__main__":
    test()
