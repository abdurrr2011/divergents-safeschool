"""
SafeSchool - Face Detector Module
===================================
Детекция (поиск) лиц на кадрах с камеры.
"""

import cv2
import time


class FaceDetector:
    """Класс для детекции лиц"""
    
    def __init__(self):
        # Загружаем классификатор лиц (встроен в OpenCV)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Параметры
        self.scale_factor = 1.1
        self.min_neighbors = 5
        self.min_size = (30, 30)
        
        # Статистика
        self.detection_count = 0
        
        print("🔍 Face Detector инициализирован")
    
    def detect(self, frame):
        """Найти все лица на кадре"""
        if frame is None:
            return []
        
        # Конвертируем в Ч/Б (Haar Cascade требует)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Ищем лица!
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )
        
        if len(faces) > 0:
            self.detection_count += len(faces)
        
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    
    def detect_single_face(self, frame):
        """Найти ОДНО самое большое лицо"""
        faces = self.detect(frame)
        if not faces:
            return None
        return max(faces, key=lambda f: f[2] * f[3])
    
    def get_face_image(self, frame, face_location):
        """Вырезать только лицо из кадра"""
        if face_location is None:
            return None
        
        x, y, w, h = face_location
        padding = int(w * 0.1)
        
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        return frame[y1:y2, x1:x2]
    
    def draw_detections(self, frame, faces):
        """Нарисовать рамки вокруг лиц"""
        display = frame.copy()
        
        for i, (x, y, w, h) in enumerate(faces):
            # Зелёная рамка
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Текст "Face #1"
            cv2.rectangle(display, (x, y-25), (x+w, y), (0, 255, 0), -1)
            cv2.putText(display, f"Face #{i+1}", (x, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Счётчик сверху
        cv2.putText(display, f"Faces: {len(faces)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        return display


def test_face_detector():
    """Тестирование БЕЗ camera_manager (проще!)"""
    import sys
    import cv2
    
    print("\n" + "=" * 50)
    print("🔍 SafeSchool - Face Detector Test")
    print("=" * 50 + "\n")
    
    detector = FaceDetector()
    
    # Открываем камеру напрямую через OpenCV
    cam = cv2.VideoCapture(0)  # 0 = веб-камера
    
    if not cam.isOpened():
        print("❌ Не удалось открыть камеру!")
        sys.exit(1)
    
    print("✅ Смотри в камеру! Ищи ЗЕЛЁНУЮ РАМКУ вокруг лица")
    print("   Нажми Q для выхода\n")
    
    while True:
        ret, frame = cam.read()
        if not ret:
            continue
        
        faces = detector.detect(frame)
        
        if faces:
            display = detector.draw_detections(frame, faces)
        else:
            display = frame.copy()
            cv2.putText(display, "No face - look at camera!", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Face Detection', display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    print(f"\n📊 Всего найдено лиц: {detector.detection_count}")
    print("✅ Тест завершён!\n")


if __name__ == "__main__":
    test_face_detector()