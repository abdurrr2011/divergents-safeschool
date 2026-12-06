"""
SafeSchool — face_recognizer.py
================================
Распознавание лиц по embedding-ам.

Как работает:
  1. Из фото учеников извлекает embedding-и (512 чисел)
  2. При обнаружении лица в кадре — сравнивает с базой
  3. Если расстояние < threshold — РАСПОЗНАН

Author: Abdurakhman
"""

import os
import glob
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


class FaceRecognizer:

    def __init__(self, photos_dir="data/students_photos/",
                 threshold=0.65,
                 encoding_file="data/face_encodings.npz"):
        self.photos_dir = photos_dir
        self.threshold = threshold
        self.encoding_file = encoding_file

        self.known_names = []
        self.known_encodings = []

        self.app = None  # shared InsightFace (set via set_app)
        self.is_loaded = False

    def set_app(self, insightface_app):
        """Использовать общую модель InsightFace (экономия ~400MB RAM)."""
        self.app = insightface_app

    def load(self, force_reload=False):
        """
        Загрузить базу учеников из фото.

        Returns:
            True если хотя бы один ученик загружен.
        """
        # пробуем из кеша
        if not force_reload and os.path.exists(self.encoding_file):
            try:
                return self._load_cache()
            except Exception:
                pass  # кеш битый — перезагрузим

        if self.app is None:
            print("[ERROR] Нет InsightFace! Вызови set_app() сначала.")
            return False

        # ищем фото
        photo_files = set()
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
            photo_files.update(glob.glob(os.path.join(self.photos_dir, ext)))
        photo_files = sorted(photo_files)

        if not photo_files:
            print("[WARN] Нет фото в:", self.photos_dir)
            return False

        self.known_names = []
        self.known_encodings = []

        for photo_path in photo_files:
            try:
                name = os.path.splitext(os.path.basename(photo_path))[0]
                image = cv2.imread(photo_path)
                if image is None:
                    continue

                faces = self.app.get(image)
                if not faces:
                    print(f"   [SKIP] Лицо не найдено: {name}")
                    continue

                self.known_names.append(name)
                self.known_encodings.append(faces[0].embedding)
                print(f"   [OK] {name}")

            except Exception as e:
                print(f"   [ERROR] {photo_path}: {e}")

        if not self.known_names:
            return False

        self.is_loaded = True
        self._save_cache()
        print(f"[OK] Загружено учеников: {len(self.known_names)}")
        return True

    def recognize(self, embedding):
        """
        Распознать лицо по embedding-у.

        Returns:
            Dict: {"name": str, "confidence": float, "is_known": bool}
            или None если база пуста.
        """
        if not self.is_loaded or not self.known_encodings:
            return None

        best_dist = float("inf")
        best_idx = -1

        for i, known in enumerate(self.known_encodings):
            dist = self._cosine_distance(embedding, known)
            if dist < best_dist:
                best_dist = dist
                best_idx = i

        is_known = best_dist < self.threshold
        confidence = max(0.0, 1.0 - best_dist)

        return {
            "name": self.known_names[best_idx] if is_known else "Unknown",
            "confidence": confidence,
            "is_known": is_known,
        }

    def _cosine_distance(self, a, b):
        """Косинусное расстояние между двумя embedding-ами."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

    def _save_cache(self):
        target = Path(self.encoding_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as cache:
            pending = Path(cache.name)
            try:
                np.savez(
                    cache,
                    names=np.asarray(self.known_names, dtype=str),
                    encodings=np.asarray(self.known_encodings, dtype=np.float32),
                )
                cache.close()
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)

    def _load_cache(self):
        with np.load(self.encoding_file, allow_pickle=False) as data:
            names = data["names"]
            encodings = data["encodings"]
        if (names.ndim != 1 or names.dtype.kind != "U" or not names.size
                or encodings.shape != (names.size, 512)
                or encodings.dtype.kind != "f"
                or not np.isfinite(encodings).all()):
            raise ValueError("Invalid face cache")
        self.known_names = names.tolist()
        self.known_encodings = list(encodings)
        self.is_loaded = True
        print(f"[OK] База загружена из кеша: {len(self.known_names)} учеников")
        return True
