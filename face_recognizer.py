"""
SafeSchool - Face Recognizer Module (InsightFace)
==================================================
Распознавание лиц по имени с помощью InsightFace ArcFace.

Точность: ~99.5% на LFW
Не требует обучения — только сравнение embedding'ов (512 чисел).

Архитектура:
    FaceDetector  — детекция лиц, получение embedding'ов
    FaceRecognizer — загрузка базы учеников, сравнение
"""

import os
import sys
import glob
import time
import pickle

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceRecognizer:
    """
    Класс для распознавания лиц (КТО это?).

    Как работает:
    1. Загружает фото учеников из папки → получает embeddings (512 чисел)
    2. При новой детекции → сравнивает embedding с базой
    3. Если косинусное расстояние < порога → УЗНАН

    Можно использовать двумя способами:
    - Снаружи: передавать готовый embedding от FaceDetector
    - Автономно: передавать изображение (запустит детекцию внутри)
    """

    def __init__(self, photos_dir="data/students_photos/",
                 model_name="buffalo_l",
                 threshold=0.55,
                 encoding_file="data/face_encodings.pkl"):
        """
        Инициализация распознавателя.

        Args:
            photos_dir: Папка с фото учеников.
            model_name: Модель InsightFace ("buffalo_l" — большая точная).
            threshold: Порог узнавания (0.3-0.7). Меньше = строже.
            encoding_file: Файл кэша embedding'ов.
        """
        self.photos_dir = photos_dir
        self.threshold = threshold
        self.encoding_file = encoding_file
        self.model_name = model_name

        # База известных лиц
        self.known_names = []        # ["Ахмет", "Рахат", ...]
        self.known_encodings = []    # [numpy.ndarray(512), ...]
        self.known_metadata = []     # [{"photo_path": ..., "confidence": ...}, ...]

        # InsightFace (для автономной работы — получение embedding'ов из фото)
        print(f"[INFO] Загрузка Face Recognizer (InsightFace: {model_name})...")
        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=-1, det_size=(640, 640))  # CPU

        self.is_loaded = False
        print("[OK] Face Recognizer инициализирован")

    # =========================================================================
    # ЗАГРУЗКА БАЗЫ УЧЕНИКОВ
    # =========================================================================

    def load_training_data(self, force_reload=False):
        """
        Загрузка базы учеников из фото.

        Для каждого фото:
        1. Находит лицо
        2. Получает embedding (512 чисел)
        3. Сохраняет в память

        Args:
            force_reload: Игнорировать кэш и перезагрузить.

        Returns:
            True если успешно загружена хотя бы одна запись.
        """
        # Пробуем загрузить из кэша
        if not force_reload and os.path.exists(self.encoding_file):
            try:
                return self._load_encodings_from_cache()
            except Exception as e:
                print(f"[WARN] Кэш повреждён, перезагружаем: {e}")

        print(f"\n[INFO] Загрузка фото из: {self.photos_dir}")

        if not os.path.exists(self.photos_dir):
            print(f"[ERROR] Папка не найдена: {self.photos_dir}")
            print("   Создай папку и положи туда фото учеников!")
            return False

        # Ищем все фото
        photo_files = []
        for pattern in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
            photo_files.extend(glob.glob(os.path.join(self.photos_dir, pattern)))

        if not photo_files:
            print("[WARN] Фото не найдены!")
            print(f"   Положи фото в: {self.photos_dir}")
            print("   Форматы: .jpg, .jpeg, .png")
            return False

        print(f"   Найдено файлов: {len(photo_files)}\n")

        # Очищаем базу
        self.known_names = []
        self.known_encodings = []
        self.known_metadata = []

        success_count = 0
        for photo_path in photo_files:
            try:
                if self._process_student_photo(photo_path):
                    success_count += 1
            except Exception as e:
                print(f"   [ERROR] {os.path.basename(photo_path)}: {e}")

        if success_count == 0:
            print("\n[ERROR] Не удалось обработать ни одного фото!")
            return False

        self.is_loaded = True
        self._save_encodings_to_cache()
        self._print_database()

        print(f"\n[OK] База загружена: {success_count} учеников!\n")
        return True

    def _process_student_photo(self, photo_path):
        """
        Обработать одно фото ученика: найти лицо, получить embedding.

        Args:
            photo_path: Путь к файлу фото.

        Returns:
            True если лицо найдено и обработано.
        """
        filename = os.path.basename(photo_path)
        name = os.path.splitext(filename)[0]  # "[redacted]" -> "Abdu"

        image = cv2.imread(photo_path)
        if image is None:
            print(f"   [ERROR] Не могу прочитать: {filename}")
            return False

        faces = self.app.get(image)

        if len(faces) == 0:
            print(f"   [WARN] Лицо не найдено: {filename}")
            return False

        if len(faces) > 1:
            print(f"   [WARN] Найдено {len(faces)} лиц, беру первое: {filename}")

        face = faces[0]
        embedding = face.embedding  # numpy.ndarray(512,)

        self.known_names.append(name)
        self.known_encodings.append(embedding)
        self.known_metadata.append({
            "photo_path": photo_path,
            "confidence": float(face.det_score),
        })

        print(f"   [OK] Загружен: {name} (embedding: {len(embedding)} чисел)")
        return True

    # =========================================================================
    # РАСПОЗНАВАНИЕ
    # =========================================================================

    def recognize(self, face_image_or_embedding):
        """
        Распознать лицо — узнать КТО это.

        Принимает либо готовый embedding (от FaceDetector), либо изображение.
        Для максимальной производительности передавайте embedding напрямую,
        чтобы не дублировать детекцию.

        Args:
            face_image_or_embedding:
                - numpy.ndarray формы (512,) — готовый embedding
                - numpy.ndarray формы (H, W, 3) — изображение лица

        Returns:
            Словарь или None:
                {
                    "name": str,          — "Ахмет" или "Unknown"
                    "confidence": float,  — 0.0 — 1.0
                    "distance": float,    — косинусное расстояние
                    "is_known": bool,     — True если recognised
                    "match_index": int    — индекс в базе или -1
                }
        """
        if not self.is_loaded or not self.known_encodings:
            print("[ERROR] База не загружена! Сначала вызови load_training_data()")
            return None

        try:
            # Определяем тип входных данных
            embedding = self._resolve_embedding(face_image_or_embedding)
            if embedding is None:
                return None

            return self._find_best_match(embedding)

        except Exception as e:
            print(f"[ERROR] Ошибка распознавания: {e}")
            return None

    def _resolve_embedding(self, face_image_or_embedding):
        """
        Определить, что передано (изображение или embedding), и вернуть embedding.

        Returns:
            numpy.ndarray(512,) или None.
        """
        data = face_image_or_embedding

        if not isinstance(data, np.ndarray):
            return None

        # 1D массив (512,) — это уже embedding
        if data.ndim == 1:
            return data

        # 2D/3D массив — это изображение
        if data.ndim >= 2:
            faces = self.app.get(data)
            if not faces:
                return None
            return faces[0].embedding

        return None

    def _find_best_match(self, unknown_embedding):
        """
        Найти лучшее совпадение среди базы известных лиц.

        Returns:
            Словарь с результатом распознавания.
        """
        best_distance = float("inf")
        best_idx = -1

        for idx, known_encoding in enumerate(self.known_encodings):
            distance = self._cosine_distance(unknown_embedding, known_encoding)

            if distance < best_distance:
                best_distance = distance
                best_idx = idx

        is_known = best_distance < self.threshold
        confidence = max(0.0, 1.0 - best_distance)

        if is_known and best_idx >= 0:
            name = self.known_names[best_idx]
        else:
            name = "Unknown"

        return {
            "name": name,
            "confidence": confidence,
            "distance": best_distance,
            "is_known": is_known,
            "match_index": best_idx if is_known else -1,
        }

    @staticmethod
    def _cosine_distance(embedding1, embedding2):
        """
        Косинусное расстояние между двумя embedding'ами.

        Returns:
            float: 0 = идентичны, ~0 = похожи, ~2 = совершенно разные.
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 1.0

        cosine_similarity = dot_product / (norm1 * norm2)
        return 1.0 - cosine_similarity

    # =========================================================================
    # УПРАВЛЕНИЕ БАЗОЙ
    # =========================================================================

    def get_student_name(self, recognition_result):
        """
        Получить отформатированную строку для отображения.

        Args:
            recognition_result: Словарь от recognize().

        Returns:
            "Имя (95%)" или "Unknown".
        """
        if recognition_result is None:
            return "Unknown"

        name = recognition_result["name"]
        conf = recognition_result["confidence"] * 100
        return f"{name} ({conf:.0f}%)"

    def add_student(self, photo_path, name=None):
        """
        Добавить нового ученика в базу (без перезагрузки всей базы).

        Args:
            photo_path: Путь к файлу фото.
            name: Имя ученика. Если None — берётся из имени файла.

        Returns:
            True если успешно.
        """
        if name is None:
            name = os.path.splitext(os.path.basename(photo_path))[0]

        try:
            image = cv2.imread(photo_path)
            if image is None:
                print(f"[ERROR] Не могу прочитать: {photo_path}")
                return False

            faces = self.app.get(image)
            if not faces:
                print(f"[ERROR] Лицо не найдено: {photo_path}")
                return False

            self.known_names.append(name)
            self.known_encodings.append(faces[0].embedding)
            self.known_metadata.append({"photo_path": photo_path})

            self._save_encodings_to_cache()
            self.is_loaded = True

            print(f"[OK] Ученик добавлен: {name}")
            return True

        except Exception as e:
            print(f"[ERROR] Ошибка добавления: {e}")
            return False

    def remove_student(self, name):
        """
        Удалить ученика из базы.

        Args:
            name: Имя ученика.

        Returns:
            True если найден и удалён.
        """
        if name in self.known_names:
            idx = self.known_names.index(name)
            self.known_names.pop(idx)
            self.known_encodings.pop(idx)
            self.known_metadata.pop(idx)
            self._save_encodings_to_cache()
            print(f"[OK] Ученик удалён: {name}")
            return True
        return False

    # =========================================================================
    # КЭШ
    # =========================================================================

    def _save_encodings_to_cache(self):
        """Сохранить embedding'ы в файл для быстрой загрузки."""
        encoding_dir = os.path.dirname(self.encoding_file)
        if encoding_dir:
            os.makedirs(encoding_dir, exist_ok=True)

        data = {
            "names": self.known_names,
            "encodings": self.known_encodings,
            "metadata": self.known_metadata,
        }

        with open(self.encoding_file, "wb") as f:
            pickle.dump(data, f)

    def _load_encodings_from_cache(self):
        """Загрузить embedding'ы из файла."""
        with open(self.encoding_file, "rb") as f:
            data = pickle.load(f)

        self.known_names = data["names"]
        self.known_encodings = data["encodings"]
        self.known_metadata = data.get("metadata", [])
        self.is_loaded = True

        print(f"[OK] База загружена из кэша: {len(self.known_names)} учеников")
        self._print_database()
        return True

    # =========================================================================
    # СТАТИСТИКА И ОТОБРАЖЕНИЕ
    # =========================================================================

    def _print_database(self):
        """Показать загруженную базу учеников."""
        print(f"\nБАЗА УЧЕНИКОВ ({len(self.known_names)} человек):")
        print("-" * 40)
        for i, name in enumerate(self.known_names):
            print(f"   {i + 1}. {name}")
        print("-" * 40)

    def get_info(self):
        """Информация о распознавателе."""
        return {
            "model": f"InsightFace {self.model_name}",
            "total_students": len(self.known_names),
            "threshold": self.threshold,
            "is_loaded": self.is_loaded,
        }


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test_face_recognizer():
    """
    Тестирование распознавания InsightFace.

    Запуск: python face_recognizer.py
    """
    print("\n" + "=" * 60)
    print("SafeSchool - Face Recognizer Test (InsightFace)")
    print("=" * 60 + "\n")

    recognizer = FaceRecognizer(
        photos_dir="data/students_photos/",
        threshold=0.55,
    )

    print("Шаг 1: Загрузка базы...\n")
    if not recognizer.load_training_data():
        print("\nСоветы:")
        print("   1. Создай папку: data/students_photos/")
        print("   2. Положи туда фото:")
        print("      data/students_photos/[redacted]")
        print("      data/students_photos/Rahat.jpg")
        print("   3. Запусти снова!\n")
        return

    print("Шаг 2: Камера...\n")
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("[ERROR] Не удалось открыть камеру!")
        return

    print("[OK] Смотри в камеру!")
    print("   ЗЕЛЁНЫЙ = Узнан")
    print("   КРАСНЫЙ = Неизвестный")
    print("   Нажми Q для выхода\n")

    fps_time = time.time()
    fps_count = 0
    skip = 0

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        fps_count += 1
        now = time.time()
        if now - fps_time >= 1.0:
            print(f"\rFPS: {fps_count}", end="")
            fps_count = 0
            fps_time = now

        frame = cv2.flip(frame, 1)  # Зеркало

        # Детекция лиц
        faces = recognizer.app.get(frame)
        display = frame.copy()

        if faces:
            skip += 1
            if skip % 5 != 0:
                cv2.imshow("InsightFace Recognition", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            face = faces[0]
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            # Распознаём по embedding
            result = recognizer.recognize(face.embedding)

            if result and result["is_known"]:
                name = recognizer.get_student_name(result)
                color = (0, 255, 0)
                label = f"RECOGNIZED: {name}"
                print(f"\r{name}", end="")
            else:
                color = (0, 0, 255)
                label = "UNKNOWN"
                dist = result["distance"] if result else 0
                print(f"\rUnknown (dist: {dist:.3f})", end="")

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(display, (x1, y2), (x2, y2 + 30), color, -1)
            cv2.putText(
                display, label, (x1 + 5, y2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
        else:
            cv2.putText(
                display, "No face", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
            )

        cv2.imshow("InsightFace Recognition", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    info = recognizer.get_info()
    print(f"\nСтатистика:")
    print(f"   Модель: {info['model']}")
    print(f"   Учеников в базе: {info['total_students']}")
    print(f"   Порог: {info['threshold']}")
    print("[OK] Тест завершён!\n")


if __name__ == "__main__":
    test_face_recognizer()
