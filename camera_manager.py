"""
SafeSchool — camera_manager.py
================================
Захват кадров с камеры.

Author: Abdurakhman
"""

import time
import cv2


class CameraManager:

    def __init__(self, source=0, width=1280, height=720, mirror=True):
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror

        self.camera = None
        self.is_running = False

        # статистика FPS
        self.frame_count = 0
        self.fps = 0.0
        self._fps_time = time.time()
        self._fps_frames = 0

    def start(self):
        """Открыть камеру. Возвращает True если успешно."""
        self.camera = cv2.VideoCapture(self.source)
        if not self.camera.isOpened():
            print("[ERROR] Не удалось открыть камеру!")
            return False

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self.frame_count = 0
        self._fps_time = time.time()
        self._fps_frames = 0
        self.is_running = True

        print(f"[OK] Камера запущена")
        return True

    def get_frame(self):
        """Прочитать один кадр. Возвращает numpy.ndarray или None."""
        if not self.is_running:
            return None

        ret, frame = self.camera.read()
        if not ret or frame is None:
            return None

        self.frame_count += 1
        self._fps_frames += 1

        elapsed = time.time() - self._fps_time
        if elapsed >= 1.0:
            self.fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_time = time.time()

        if self.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def stop(self):
        """Закрыть камеру."""
        self.is_running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        print(f"[OK] Камера остановлена (кадров: {self.frame_count})")
