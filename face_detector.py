"""
SafeSchool — face_detector.py
==============================
Поиск лиц с помощью InsightFace (ArcFace).

Model: buffalo_l (~200MB, скачается при первом запуске)
Выдаёт: bounding box + 512-мерный embedding для каждого лица.

Author: Abdurakhman
"""

from insightface.app import FaceAnalysis


class FaceDetector:

    def __init__(self, model_name="buffalo_l", tolerance=0.65):
        self.model_name = model_name
        self.tolerance = tolerance

        print(f"[INFO] Загрузка InsightFace ({model_name})...")
        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        print("[OK] InsightFace загружен")

    def detect(self, frame):
        """
        Найти все лица в кадре.

        Returns:
            Список Face-объектов. Каждый содержит:
                - bbox [x1, y1, x2, y2]
                - embedding (512 чисел)
                - det_score (уверенность 0-1)
        """
        if frame is None:
            return []
        return self.app.get(frame)
    