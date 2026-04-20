"""
SafeSchool - Main Module
==========================
Главный файл системы. Соединяет все модули в одну цепочку:

    Камера → Детекция лиц → Распознавание → Определение прохода → Уведомление

Автор: Абдурахман
Школа: Divergents Leadership School
Город: Усть-Каменогорск

Архитектура (одна камера — два прохода):

    Камера (camera_manager)
        ↓
    Детекция лиц (face_detector)
        ↓
    Распознавание: кто это? (face_recognizer)
        ↓
    Через какой проход? (zone_checker)
        ↓
    Формирование алерта (alert_system)
        ↓
    Уведомление охраннику (notification)
"""

import sys
import os
import time

# Добавляем папку проекта в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ===================== РУССКИЙ ТЕКСТ В OPENCV =====================
# cv2.putText НЕ поддерживает кириллицу.
# Поэтому используем Pillow (PIL) для русского текста.

# Путь к шрифту с кириллицей (ищем в системе)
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
    """
    Нарисовать русский текст на кадре (BGR numpy array).

    Args:
        frame: Кадр (numpy.ndarray, BGR).
        text: Текст (поддерживает кириллицу).
        pos: Позиция (x, y) — левый верхний угол.
        font_size: Размер шрифта в пикселях.
        color: Цвет текста (R, G, B) для PIL.
        bg_color: Фон за текстом (R, G, B) или None.
    """
    x, y = pos

    # Конвертируем BGR (OpenCV) → RGB (PIL)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_img)

    # Загружаем шрифт
    try:
        font = ImageFont.truetype(_FONT_PATH, font_size) if _FONT_PATH else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    # Если нужен фон — рисуем прямоугольник
    if bg_color is not None:
        bbox = draw.textbbox((x, y), text, font=font)
        padding = 4
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding],
            fill=bg_color,
        )

    # Рисуем текст
    draw.text((x, y), text, font=font, fill=color)

    # Конвертируем обратно RGB → BGR
    frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    frame[:] = frame_bgr

from config import (
    CAMERAS, DATABASE, TELEGRAM, FACE_RECOGNITION,
    SYSTEM, UI_CONFIG, LOGGING_CONFIG, PASSAGES, COOLDOWNS,
    ensure_directories, get_database_path,
)
from camera_manager import CameraManager
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from zone_checker import ZoneChecker
from alert_system import AlertSystem
from notification import NotificationManager
from database import Database


class SafeSchoolApp:
    """
    Главное приложение SafeSchool.

    Запускает камеру, детектирует и распознаёт лица,
    определяет через какой проход прошёл человек,
    и отправляет уведомление охраннику.
    """

    def __init__(self):
        """Инициализация всех модулей."""
        print("\n" + "=" * 60)
        print(f"SafeSchool v{SYSTEM['version']}")
        print(f"{SYSTEM['school_name']}, {SYSTEM['city']}")
        print("=" * 60 + "\n")

        # 1. Создаём папки
        ensure_directories()

        # 2. База данных
        print("[1/6] База данных...")
        self.database = Database(db_path=get_database_path())

        # 3. Камера
        print("\n[2/6] Камера...")
        camera_cfg = CAMERAS.get("webcam", {})
        self.camera = CameraManager(
            source=camera_cfg.get("source", 0),
            width=camera_cfg.get("width", 1280),
            height=camera_cfg.get("height", 720),
            mirror=camera_cfg.get("mirror", True),
        )

        # 4. Детекция лиц
        print("\n[3/6] Детекция лиц...")
        self.detector = FaceDetector(
            model_name=FACE_RECOGNITION.get("model_name", "buffalo_l"),
            cpu=True,
            tolerance=FACE_RECOGNITION.get("tolerance", 0.55),
        )

        # 5. Распознавание лиц (загрузка базы учеников)
        print("\n[4/6] Распознавание лиц...")
        self.recognizer = FaceRecognizer(
            photos_dir=FACE_RECOGNITION.get("photos_dir", "data/students_photos/"),
            model_name=FACE_RECOGNITION.get("model_name", "buffalo_l"),
            threshold=FACE_RECOGNITION.get("tolerance", 0.55),
            encoding_file=FACE_RECOGNITION.get("encodings_file", "data/face_encodings.pkl"),
        )
        self.recognizer.load_training_data()

        # 6. Zone Checker (одна камера — два прохода)
        print("\n[5/6] Zone Checker...")
        self.zone_checker = ZoneChecker(
            passages_config=PASSAGES,
            cooldowns_config=COOLDOWNS,
        )

        # 7. Alert System
        print("\n[5/6] Alert System...")
        self.alert_system = AlertSystem(
            database=self.database,
            school_name=SYSTEM.get("school_name", "SafeSchool"),
        )

        # 8. Уведомления (Telegram)
        print("\n[6/6] Уведомления...")
        self.notifier = NotificationManager(
            bot_token=TELEGRAM.get("bot_token", ""),
            chat_id=TELEGRAM.get("chat_id", ""),
            enabled=TELEGRAM.get("enabled", False),
        )

        # Настройки UI
        self.ui_config = UI_CONFIG
        self.colors = UI_CONFIG.get("colors", {})

        # Статистика сессии
        self.session_start = time.time()
        self.detections_count = 0
        self.notifications_count = 0

        print("\n" + "=" * 60)
        print("[OK] Все модули загружены!")
        print("=" * 60 + "\n")

    def run(self):
        """
        Главный цикл приложения.

        Один кадр обрабатывается так:
        1. Читаем кадр с камеры
        2. Детектируем все лица
        3. Для каждого лица:
           a. Распознаём (кто это?)
           b. Определяем проход (Проход 1 или Проход 2)
           c. Формируем алерт
           d. Отправляем уведомление
        4. Рисуем UI и показываем
        """
        # Открываем камеру
        if not self.camera.start():
            print("[ERROR] Не удалось запустить камеру!")
            print("        Проверь что камера подключена.")
            return

        window_name = UI_CONFIG.get("window_name", "SafeSchool")
        print(f"[OK] Камера запущена! Окно: '{window_name}'")
        print("     Нажми Q = выход, S = скриншот, I = статистика\n")

        # Счётчик для пропуска кадров (производительность)
        process_every = 2  # Обрабатываем каждый 2-й кадр
        frame_skip = 0

        try:
            while True:
                # 1. Читаем кадр
                frame = self.camera.get_frame()
                if frame is None:
                    continue

                frame_skip += 1
                display = frame.copy()

                # 2. Детекция лиц (каждый N-й кадр для производительности)
                faces = []
                try:
                    if frame_skip % process_every == 0:
                        faces = self.detector.detect(frame)
                except Exception as e:
                    print(f"[ERROR] Детекция лиц: {e}")
                    faces = []

                # 3. Обрабатываем каждое найденное лицо
                if faces:
                    try:
                        self._process_faces(faces, frame)
                    except Exception as e:
                        print(f"[ERROR] Обработка лиц: {e}")

                    # Рисуем рамки
                    display = self._draw_faces(display, faces)
                else:
                    # Нет лиц — проверяем движение (для неизвестных)
                    try:
                        zone_result = self.zone_checker.check(frame=frame)
                        if zone_result.get("alert"):
                            alert_data = self.alert_system.process(zone_result)
                            if alert_data.get("send"):
                                self.notifier.send_alert(alert_data)
                                self.notifications_count += 1
                    except Exception as e:
                        print(f"[ERROR] ZoneChecker: {e}")

                # 4. Рисуем UI
                display = self._draw_ui(display, len(faces))

                # 5. Рисуем зоны проходов
                display = self.zone_checker.draw_overlay(display, {"alert": False})

                # 6. Показываем
                cv2.imshow(window_name, display)

                # 7. Клавиши
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    self.camera.take_screenshot()
                elif key == ord("i"):
                    self._print_statistics()

        except KeyboardInterrupt:
            print("\n[INFO] Остановлено пользователем (Ctrl+C)")

        finally:
            self._shutdown()

    def _process_faces(self, faces, frame):
        """
        Обработать все найденные лица на кадре.

        Args:
            faces: Список Face объектов от FaceDetector.
            frame: Кадр.
        """
        for face in faces:
            try:
                # Получаем bbox
                if not hasattr(face, 'bbox'):
                    continue
                face_bbox = face.bbox.tolist()

                # Получаем embedding
                embedding = getattr(face, 'embedding', None)
                if embedding is None:
                    continue

                # Распознаём кто это
                recognition = self.recognizer.recognize(embedding)

                # Определяем через какой проход
                zone_result = self.zone_checker.check(
                    frame=frame,
                    face_result=recognition,
                    face_bbox=face_bbox,
                )

                if not zone_result.get("alert"):
                    continue

                self.detections_count += 1

                # Формируем алерт
                alert_data = self.alert_system.process(
                    zone_result=zone_result,
                    face_result=recognition,
                )

                # Отправляем уведомление
                if alert_data.get("send"):
                    self.notifier.send_alert(alert_data)
                    self.notifications_count += 1

                # Рисуем рамку с результатом
                self._draw_face_result(frame, face, recognition, zone_result)

            except Exception as e:
                print(f"[ERROR] Обработка одного лица: {e}")

    def _draw_face_result(self, frame, face, recognition, zone_result):
        """Нарисовать рамку и информацию об одном лице."""
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # Цвет рамки
        if recognition and recognition.get("is_known"):
            color = self.colors.get("face_box", (0, 255, 0))
            name = recognition.get("name", "Unknown")
            conf = recognition.get("confidence", 0)
            label = f"{name} ({conf:.0%})"
        else:
            color = self.colors.get("unknown_person", (0, 0, 255))
            label = "Unknown"

        # Добавляем название прохода
        passage = zone_result.get("passage_name", "")
        if passage:
            label = f"{label} | {passage}"

        # Рамка
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Фон для текста
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = y1 - 10 if y1 > 30 else y2 + 20
        cv2.rectangle(frame,
                      (x1, text_y - text_h - 5),
                      (x1 + text_w + 10, text_y + 5),
                      color, -1)
        cv2.putText(frame, label, (x1 + 5, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _draw_faces(self, display, faces):
        """Нарисовать рамки всех лиц (базовые, без результатов)."""
        return display  # Уже нарисовано в _draw_face_result

    def _draw_ui(self, display, face_count):
        """Нарисовать интерфейс: FPS, счётчики, инфо."""
        h, w = display.shape[:2]

        # Тёмная панель сверху
        cv2.rectangle(display, (0, 0), (w, 45), (0, 0, 0), -1)

        # FPS
        fps = self.camera.fps
        put_text(display, f"FPS: {fps:.1f}", (10, 10),
                 font_size=22, color=(0, 255, 0))

        # Лица
        put_text(display, f"Faces: {face_count}", (170, 10),
                 font_size=22, color=(0, 255, 255))

        # Уведомления
        put_text(display, f"Alerts: {self.notifications_count}", (350, 10),
                 font_size=22, color=(0, 165, 255))

        # Школа
        school = SYSTEM.get("school_name", "")
        put_text(display, school, (w - 350, 10),
                 font_size=20, color=(200, 200, 200))

        return display

    def _print_statistics(self):
        """Вывести статистику сессии."""
        elapsed = time.time() - self.session_start
        minutes = elapsed / 60

        print("\n" + "=" * 40)
        print("SafeSchool — Статистика сессии")
        print("=" * 40)
        print(f"  Время работы:     {minutes:.1f} мин")
        print(f"  FPS:              {self.camera.fps:.1f}")
        print(f"  Всего кадров:     {self.camera.frame_count}")
        print(f"  Детекций:         {self.detections_count}")
        print(f"  Уведомлений:      {self.notifications_count}")
        print(f"  Учеников в базе:  {len(self.recognizer.known_names)}")
        print("=" * 40 + "\n")

        # Статистика БД
        if self.database:
            self.database.print_statistics()

    def _shutdown(self):
        """Корректное завершение работы."""
        print("\n[INFO] Завершение работы...")

        self.camera.stop()
        cv2.destroyAllWindows()

        # Сначала статистика (БД ещё открыта!)
        self._print_statistics()

        # Потом закрываем БД
        if self.database:
            self.database.close()

        print("[OK] SafeSchool остановлен\n")


# =============================================================================
# ЗАПУСК
# =============================================================================

def main():
    """Точка входа в систему."""
    app = SafeSchoolApp()
    app.run()


if __name__ == "__main__":
    main()
