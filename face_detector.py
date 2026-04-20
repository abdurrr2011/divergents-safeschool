"""
SafeSchool - Face Detector Module (InsightFace)
================================================
Детекция и распознавание лиц с помощью InsightFace (ArcFace).

Модель: buffalo_l (~200MB, скачивается при первом запуске)
Точность: ~99.5% на LFW
Скорость: ~50ms на лицо (GPU) / ~200ms (CPU)
"""

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis


class FaceDetector:
    """
    Класс для детекции и распознавания лиц.

    Использует InsightFace (ArcFace) - современная нейросеть
    для извлечения 512-мерных эмбеддингов и сравнения лиц.
    """

    def __init__(self, model_name="buffalo_l", cpu=True, tolerance=0.55):
        """
        Инициализация детектора лиц InsightFace.

        Args:
            model_name: Название модели.
                - "buffalo_l" — большая, точная (рекомендуется)
                - "buffalo_sc" — маленькая, быстрая
            cpu: Использовать CPU (True для MacBook без GPU).
            tolerance: Порог сходства для сравнения лиц (0.3-0.7).
                Меньше = строже, больше = мягче.
        """
        self.model_name = model_name
        self.tolerance = tolerance
        self.detection_count = 0

        print(f"[INFO] Загрузка модели InsightFace: {model_name}...")

        # Создаём анализатор лиц
        self.app = FaceAnalysis(name=model_name)

        # Загружаем веса (~200MB при первом запуске)
        if cpu:
            self.app.prepare(ctx_id=-1, det_size=(640, 640))  # CPU — высокий размер для точности
        else:
            self.app.prepare(ctx_id=0, det_size=(640, 640))  # GPU

        print("[OK] Face Detector (InsightFace) инициализирован")

    def detect(self, frame):
        """
        Найти все лица на кадре.

        Args:
            frame: Кадр с камеры (numpy.ndarray, BGR формат).

        Returns:
            Список объектов Face (InsightFace). Каждый объект содержит:
                - bbox [x1, y1, x2, y2] — координаты рамки
                - embedding (512 чисел) — цифровой отпечаток лица
                - det_score — уверенность детекции (0-1)
                - age, gender_5, gender — возраст и пол
        """
        if frame is None:
            return []

        faces = self.app.get(frame)

        if faces:
            self.detection_count += len(faces)

        return faces

    def detect_single_face(self, frame):
        """
        Найти ОДНО самое большое лицо на кадре.

        Args:
            frame: Кадр (numpy.ndarray).

        Returns:
            Face объект или None, если лиц нет.
        """
        faces = self.detect(frame)
        if not faces:
            return None

        # Берём лицо с максимальной площадью рамки
        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

    def get_embedding(self, face):
        """
        Получить embedding (цифровой отпечаток) лица.

        Args:
            face: Face объект от detect().

        Returns:
            numpy.ndarray: Массив из 512 чисел (float32) или None.
        """
        if face is None:
            return None

        return face.embedding

    def get_all_embeddings(self, frame):
        """
        Получить embeddings всех лиц на кадре.

        Args:
            frame: Кадр (numpy.ndarray).

        Returns:
            Кортеж (list_of_faces, list_of_embeddings).
        """
        faces = self.detect(frame)
        embeddings = [face.embedding for face in faces]

        return faces, embeddings

    def compare_faces(self, embedding1, embedding2):
        """
        Сравнить два лица по их embedding'ам через косинусное расстояние.

        Args:
            embedding1: Отпечаток первого лица (512 чисел).
            embedding2: Отпечаток второго лица (512 чисел).

        Returns:
            Кортеж (is_match, distance).
                - is_match (bool): True, если это один человек.
                - distance (float): Косинусное расстояние (0 = идентичны, 2 = разные).
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        cosine_similarity = dot_product / (norm1 * norm2)

        distance = 1 - cosine_similarity

        is_match = distance < self.tolerance

        return is_match, distance

    def find_best_match(self, unknown_embedding, known_encodings, known_names):
        """
        Найти лучшее совпадение среди известных лиц.

        Args:
            unknown_embedding: Embedding неизвестного лица (512 чисел).
            known_encodings: Список известных embedding'ов.
            known_names: Список имён (параллельно с known_encodings).

        Returns:
            Словарь:
                - found (bool): Найдено ли совпадение.
                - name (str): Имя или "Unknown".
                - distance (float): Расстояние до лучшего совпадения.
                - confidence (float): Уверенность (0-1).
        """
        if not known_encodings:
            return {
                "found": False,
                "name": "Unknown",
                "distance": 1.0,
                "confidence": 0.0,
            }

        best_distance = float("inf")
        best_match_idx = -1

        for idx, known_encoding in enumerate(known_encodings):
            _, distance = self.compare_faces(unknown_embedding, known_encoding)

            if distance < best_distance:
                best_distance = distance
                best_match_idx = idx

        if best_distance < self.tolerance and best_match_idx >= 0:
            confidence = 1 - best_distance
            return {
                "found": True,
                "name": known_names[best_match_idx],
                "distance": best_distance,
                "confidence": confidence,
            }

        return {
            "found": False,
            "name": "Unknown",
            "distance": best_distance,
            "confidence": 0.0,
        }

    def get_face_image(self, frame, face):
        """
        Вырезать область лица из кадра (с отступом 10%).

        Args:
            frame: Полный кадр (numpy.ndarray).
            face: Face объект от detect().

        Returns:
            numpy.ndarray: Обрезанное изображение лица или None.
        """
        if face is None or frame is None:
            return None

        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # Отступ 10% вокруг лица
        padding_x = int((x2 - x1) * 0.1)
        padding_y = int((y2 - y1) * 0.1)

        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding_x)
        y1 = max(0, y1 - padding_y)
        x2 = min(w, x2 + padding_x)
        y2 = min(h, y2 + padding_y)

        return frame[y1:y2, x1:x2]

    def draw_detections(self, frame, faces, recognitions=None):
        """
        Нарисовать рамки вокруг лиц с именами и уверенностью.

        Args:
            frame: Кадр (numpy.ndarray).
            faces: Список Face объектов.
            recognitions: Список словарей с результатами распознавания
                (опционально). Каждый: {"name": str, "confidence": float, "found": bool}.

        Returns:
            numpy.ndarray: Кадр с нарисованными рамками.
        """
        display = frame.copy()

        for i, face in enumerate(faces):
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            # Определяем имя, цвет и уверенность
            if recognitions and i < len(recognitions):
                rec = recognitions[i]
                name = rec.get("name", f"Face #{i + 1}")
                conf = rec.get("confidence", face.det_score)

                if rec.get("found"):
                    color = (0, 255, 0)    # Зелёный = известный
                else:
                    color = (0, 0, 255)    # Красный = неизвестный
            else:
                name = f"Face #{i + 1}"
                conf = face.det_score
                color = (0, 255, 0)

            label = f"{name} ({conf:.0%})"

            # Рамка
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            # Фон для текста
            text_y = y1 - 10 if y1 > 30 else y2 + 20
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                display,
                (x1, text_y - text_h - 5),
                (x1 + text_w, text_y + 5),
                color,
                -1,
            )

            # Текст
            cv2.putText(
                display,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        # Счётчик лиц
        cv2.putText(
            display,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        return display

    def get_info(self):
        """Получить статистику детектора."""
        return {
            "model": self.model_name,
            "tolerance": self.tolerance,
            "total_detections": self.detection_count,
            "type": "InsightFace ArcFace",
        }


def test_face_detector():
    """
    Тестирование InsightFace детектора.

    Запуск: python face_detector.py
    """
    import sys

    print("\n" + "=" * 60)
    print("SafeSchool - Face Detector Test (InsightFace)")
    print("=" * 60 + "\n")

    detector = FaceDetector(model_name="buffalo_l", cpu=True, tolerance=0.55)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Не удалось открыть камеру!")
        sys.exit(1)

    print("[OK] Смотри в камеру! InsightFace ищет твоё лицо...")
    print("   ЗЕЛЁНАЯ рамка = лицо найдено")
    print("   RED рамка = неизвестный (нет в базе)")
    print("   Нажми Q для выхода\n")

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        # Зеркалим (селфи-режим)
        frame = cv2.flip(frame, 1)

        # Детектируем лица
        faces = detector.detect(frame)

        if faces:
            display = detector.draw_detections(frame, faces)

            face = faces[0]
            embedding = detector.get_embedding(face)
            print(
                f"\rЛиц найдено: {len(faces)} | "
                f"Embedding размер: {len(embedding)} | "
                f"Уверенность: {face.det_score:.2f}",
                end="",
            )
        else:
            display = frame.copy()
            cv2.putText(
                display,
                "No face - look at camera!",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        cv2.imshow("InsightFace Detection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    info = detector.get_info()
    print(f"\nСтатистика:")
    print(f"   Модель: {info['model']}")
    print(f"   Порог: {info['tolerance']}")
    print(f"   Всего детекций: {info['total_detections']}")
    print("[OK] Тест завершён!\n")


if __name__ == "__main__":
    test_face_detector()
