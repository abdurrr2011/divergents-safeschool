"""
SafeSchool — camera_manager.py
================================
Захват кадров с одной или нескольких камер.
Поддержка NVR (автоматический поиск каналов).
Автоматическое переподключение при потере сети.

Author: Abdurakhman
"""

import time
import threading
import cv2


class CameraManager:
    """Одна камера (веб-камера или RTSP)."""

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


class MultiCameraManager:
    """
    Несколько камер с NVR.
    Автоматически находит рабочие каналы.
    Автоматически переподключается при потере сети.
    """

    def __init__(self, nvr_config):
        """
        Args:
            nvr_config: dict из config.py -> NVR
        """
        self.config = nvr_config
        self.cameras = []
        self.is_running = False

        # автопереподключение
        self._reconnect_interval = nvr_config.get("reconnect_seconds", 10)
        self._reconnect_thread = None
        self._stop_reconnect = False

    def discover_cameras(self):
        """
        Автоматически найти все рабочие камеры на всех NVR.
        Возвращает список найденных камер.
        """
        found = []

        for device in self.config["devices"]:
            ip = device["ip"]
            login = device["login"]
            password = device["password"]
            port = device["port"]
            max_ch = device["max_channels"]
            dev_name = device["name"]
            subtype = self.config.get("subtype", 1)

            print(f"\n[SCAN] {dev_name} ({ip})...")

            for ch in range(1, max_ch + 1):
                url = f"rtsp://{login}:{password}@{ip}:{port}/cam/realmonitor?channel={ch}&subtype={subtype}"

                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        h, w = frame.shape[:2]
                        cam_info = {
                            "name": f"{dev_name} Ch{ch}",
                            "nvr_name": dev_name,
                            "channel": ch,
                            "url": url,
                            "resolution": f"{w}x{h}",
                            "camera": None,
                            "enabled": True,
                            # для автопереподключения
                            "fail_count": 0,
                            "reconnecting": False,
                            "was_enabled": True,
                        }
                        found.append(cam_info)
                        print(f"   [OK] Канал {ch}: {w}x{h}")
                    else:
                        print(f"   [---] Канал {ch}: нет кадра")
                    cap.release()

        return found

    def start(self, cameras=None):
        """
        Запустить все найденные камеры.
        cameras: список из discover_cameras() или None = авто-поиск.
        """
        if cameras is None:
            cameras = self.discover_cameras()

        if not cameras:
            print("[ERROR] Камеры не найдены! Проверь NVR настройки.")
            return False

        self.cameras = cameras
        opened = 0

        for cam in self.cameras:
            url = cam["url"]
            cap = cv2.VideoCapture(url)

            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cam["camera"] = cap
                cam["fps"] = 0.0
                cam["_fps_time"] = time.time()
                cam["_fps_frames"] = 0
                cam["fail_count"] = 0
                cam["reconnecting"] = False
                cam["enabled"] = True
                opened += 1
                print(f"[OK] {cam['name']} запущена")
            else:
                cam["camera"] = None
                cam["enabled"] = False
                cam["was_enabled"] = True
                print(f"[FAIL] {cam['name']} — не открылась")

        self.is_running = True

        # запускаем поток автопереподключения
        self._stop_reconnect = False
        self._reconnect_thread = threading.Thread(target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

        print(f"\n[OK] Запущено {opened}/{len(cameras)} камер")
        print(f"[OK] Автопереподключение: каждые {self._reconnect_interval} сек")
        return opened > 0

    def get_frame(self, cam_index):
        """
        Получить кадр с камеры по индексу.
        Возвращает (frame, camera_info) или (None, None).
        """
        if not self.is_running or cam_index >= len(self.cameras):
            return None, None

        cam = self.cameras[cam_index]
        if not cam["enabled"] or cam["camera"] is None:
            return None, None

        cap = cam["camera"]
        ret, frame = cap.read()

        if ret and frame is not None:
            # кадр пришёл — сбрасываем счётчик ошибок
            cam["fail_count"] = 0
            cam["reconnecting"] = False

            # FPS
            cam["_fps_frames"] += 1
            elapsed = time.time() - cam["_fps_time"]
            if elapsed >= 1.0:
                cam["fps"] = cam["_fps_frames"] / elapsed
                cam["_fps_frames"] = 0
                cam["_fps_time"] = time.time()

            return frame, cam

        # кадр не пришёл
        cam["fail_count"] += 1

        # после 5 неудач — помечаем как отключённую
        if cam["fail_count"] >= 5 and cam["enabled"]:
            cam["enabled"] = False
            print(f"[WARN] {cam['name']} — отключилась (попытка переподключения...)")

        return None, None

    def get_all_frames(self):
        """Получить кадры со всех камер. Возвращает список (frame, cam_info)."""
        results = []
        for i in range(len(self.cameras)):
            frame, info = self.get_frame(i)
            results.append((frame, info))
        return results

    def _reconnect_loop(self):
        """Поток: автоматически переподключает отключённые камеры."""
        while not self._stop_reconnect:
            time.sleep(self._reconnect_interval)

            if not self.is_running:
                continue

            for cam in self.cameras:
                # переподключаем только те что были включены но отключились
                if cam["enabled"] or not cam["was_enabled"]:
                    continue
                if cam["reconnecting"]:
                    continue

                cam["reconnecting"] = True
                cam["fail_count"] = 0

                try:
                    # закрываем старое подключение
                    if cam["camera"] is not None:
                        cam["camera"].release()
                        cam["camera"] = None

                    # пробуем подключиться заново
                    cap = cv2.VideoCapture(cam["url"])
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                            cam["camera"] = cap
                            cam["enabled"] = True
                            cam["fail_count"] = 0
                            cam["fps"] = 0.0
                            cam["_fps_time"] = time.time()
                            cam["_fps_frames"] = 0
                            cam["reconnecting"] = False
                            print(f"[RECONNECT] {cam['name']} — переподключена!")
                            continue

                    cam["camera"] = None
                    cam["enabled"] = False
                    cam["reconnecting"] = False

                except Exception:
                    cam["reconnecting"] = False

    @property
    def active_count(self):
        """Сколько камер сейчас работает."""
        return sum(1 for c in self.cameras if c["enabled"] and c["camera"] is not None)

    @property
    def fps(self):
        return self.total_fps

    def stop(self):
        """Закрыть все камеры и остановить автопереподключение."""
        self.is_running = False
        self._stop_reconnect = True

        if self._reconnect_thread is not None:
            self._reconnect_thread.join(timeout=3)

        for cam in self.cameras:
            if cam["camera"] is not None:
                cam["camera"].release()
                cam["camera"] = None

        print(f"[OK] Все камеры остановлены ({len(self.cameras)} шт.)")
