"""
SafeSchool - Camera Manager
=============================
Управление камерой (одна камера — оба прохода).

Для MVP: веб-камера MacBook.
Для продакшена: IP-камера (RTSP).

Автор: Абдурахман

Использование:
    cam = CameraManager(source=0)
    cam.start()

    while True:
        frame = cam.get_frame()
        if frame:
            # ... обрабатываем кадр ...

        if cv2.waitKey(1) == ord('q'):
            break

    cam.stop()
"""

import os
import time

import cv2


class CameraManager:
    """
    Управление одной камерой: захват кадров, статистика, скриншоты, запись.
    """

    def __init__(self, source=0, width=1280, height=720, mirror=True):
        """
        Args:
            source: 0 = встроенная камера, 1 = внешняя, "rtsp://..." = IP.
            width: Ширина кадра (1280).
            height: Высота кадра (720).
            mirror: Зеркалить как селфи (True).
        """
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror

        # Объект камеры OpenCV
        self.camera = None

        # Флаги состояния
        self.is_running = False
        self.is_started = False

        # Статистика
        self.frame_count = 0
        self.fps = 0.0
        self._fps_time = time.time()
        self._fps_frames = 0

        # Реальное разрешение (после запуска)
        self.actual_width = width
        self.actual_height = height

        print(f"[INFO] Camera Manager: source={source}, {width}x{height}")

    # =========================================================================
    # ОСНОВНЫЕ МЕТОДЫ
    # =========================================================================

    def start(self):
        """
        Открыть и запустить камеру.

        Returns:
            True если камера запущена успешно.
        """
        if self.is_started:
            print("[WARN] Камера уже запущена!")
            return True

        try:
            self.camera = cv2.VideoCapture(self.source)

            if not self.camera.isOpened():
                raise RuntimeError("Не удалось открыть камеру!")

            # Настраиваем разрешение
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            # Читаем реальное разрешение (камера может не поддерживать запрошенное)
            self.actual_width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.actual_height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Сбрасываем счётчики
            self.frame_count = 0
            self._fps_time = time.time()
            self._fps_frames = 0

            self.is_running = True
            self.is_started = True

            print(f"[OK] Камера запущена: {self.actual_width}x{self.actual_height}")
            print(f"     Зеркалирование: {'ВКЛ' if self.mirror else 'ВЫКЛ'}")

            return True

        except Exception as e:
            print(f"[ERROR] Ошибка запуска камеры: {e}")
            self.is_running = False
            self.is_started = False
            return False

    def get_frame(self):
        """
        Прочитать один кадр с камеры.

        Returns:
            numpy.ndarray (BGR) или None.
        """
        if not self.is_running or self.camera is None:
            return None

        try:
            ret, frame = self.camera.read()

            if not ret or frame is None:
                return None

            # Статистика
            self.frame_count += 1
            self._fps_frames += 1

            elapsed = time.time() - self._fps_time
            if elapsed >= 1.0:
                self.fps = self._fps_frames / elapsed
                self._fps_frames = 0
                self._fps_time = time.time()

            # Зеркалирование
            if self.mirror:
                frame = cv2.flip(frame, 1)

            return frame

        except Exception as e:
            print(f"[ERROR] Ошибка чтения кадра: {e}")
            return None

    def stop(self):
        """Остановить камеру и освободить ресурсы."""
        if not self.is_started:
            return

        self.is_running = False

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        self.is_started = False

        print(f"[OK] Камера остановлена. Кадров: {self.frame_count}, FPS: {self.fps:.1f}")

    # =========================================================================
    # КАДР С ИНФОРМАЦИЕЙ
    # =========================================================================

    def get_frame_with_info(self):
        """
        Получить кадр вместе с информацией о нём.

        Returns:
            Кортеж (frame, info_dict) или (None, None).
        """
        frame = self.get_frame()

        if frame is None:
            return None, None

        info = {
            "frame_number": self.frame_count,
            "fps": round(self.fps, 1),
            "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
            "source": self.source,
        }

        return frame, info

    def draw_info(self, frame, show_fps=True, show_counter=True):
        """
        Нарисовать информационную панель на кадре.

        Args:
            frame: Кадр (numpy.ndarray).
            show_fps: Показать FPS.
            show_counter: Показать номер кадра.

        Returns:
            Кадр с информацией.
        """
        display = frame.copy()
        h, w = display.shape[:2]

        # Тёмная полоска сверху
        cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)

        # Собираем тексты
        texts = []
        if show_fps:
            texts.append(f"FPS: {self.fps:.1f}")
        if show_counter:
            texts.append(f"Frame: {self.frame_count}")

        # Рисуем с отступами (не наезжают друг на друга)
        x = 10
        for text in texts:
            cv2.putText(display, text, (x, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            x += tw + 30  # Отступ между текстами

        return display

    # =========================================================================
    # СКРИНШОТЫ И ЗАПИСЬ
    # =========================================================================

    def take_screenshot(self, save_path="screenshots/", filename=None):
        """
        Сохранить текущий кадр как фото.

        Args:
            save_path: Папка для сохранения.
            filename: Имя файла (автоматически если None).

        Returns:
            Путь к файлу или None.
        """
        frame = self.get_frame()
        if frame is None:
            print("[ERROR] Не удалось сделать скриншот (нет кадра)")
            return None

        os.makedirs(save_path, exist_ok=True)

        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"

        full_path = os.path.join(save_path, filename)
        cv2.imwrite(full_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        print(f"[OK] Скриншот: {full_path}")
        return full_path

    def record_video(self, duration_seconds=5, output_path="recordings/",
                     filename=None):
        """
        Записать короткое видео (при нарушении, например).

        Args:
            duration_seconds: Длительность записи (сек).
            output_path: Папка для сохранения.
            filename: Имя файла (автоматически если None).

        Returns:
            Путь к видеофайлу или None.
        """
        if not self.is_running:
            print("[ERROR] Камера не запущена!")
            return None

        os.makedirs(output_path, exist_ok=True)

        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"clip_{timestamp}.avi"

        full_path = os.path.join(output_path, filename)

        # Берём один кадр чтобы узнать реальный размер
        first_frame = self.get_frame()
        if first_frame is None:
            print("[ERROR] Не удалось начать запись (нет кадра)")
            return None

        real_h, real_w = first_frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(full_path, fourcc, 20.0, (real_w, real_h))

        # Пишем первый кадр
        out.write(first_frame)

        print(f"[INFO] Запись видео: {duration_seconds} сек...")

        start_time = time.time()
        try:
            while (time.time() - start_time) < duration_seconds:
                frame = self.get_frame()
                if frame is not None:
                    out.write(frame)

                # Не блокируем — используем waitKey вместо time.sleep
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Запись остановлена пользователем")
                    break

        finally:
            out.release()

        print(f"[OK] Видео сохранено: {full_path}")
        return full_path

    # =========================================================================
    # ИНФОРМАЦИЯ
    # =========================================================================

    def get_info(self):
        """Получить информацию о камере."""
        return {
            "source": self.source,
            "resolution": f"{self.actual_width}x{self.actual_height}",
            "is_running": self.is_running,
            "mirror": self.mirror,
            "total_frames": self.frame_count,
            "current_fps": round(self.fps, 2),
        }

    def __del__(self):
        """Деструктор — автоматически освобождает камеру."""
        self.stop()


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test_camera():
    """
    Тестирование камеры.

    Запуск: python camera_manager.py
    """
    print("\n" + "=" * 50)
    print("SafeSchool - Тестирование камеры")
    print("=" * 50 + "\n")

    cam = CameraManager(
        source=0,
        width=1280,
        height=720,
        mirror=True,
    )

    if not cam.start():
        print("[ERROR] Не удалось запустить камеру!")
        return

    print("\nНажми Q = выход, S = скриншот\n")

    while True:
        frame, info = cam.get_frame_with_info()

        if frame is None:
            continue

        display = cam.draw_info(frame, show_fps=True, show_counter=True)
        cv2.imshow("SafeSchool - Camera Test", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            cam.take_screenshot()

    cam.stop()
    cv2.destroyAllWindows()

    info = cam.get_info()
    print(f"\nСтатистика:")
    print(f"   Всего кадров: {info['total_frames']}")
    print(f"   Средний FPS: {info['current_fps']}")
    print("[OK] Тест завершён!\n")


if __name__ == "__main__":
    test_camera()
