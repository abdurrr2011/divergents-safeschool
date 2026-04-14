# СОБИРАЕТ ВСЁ ВМЕСТЕ!

from config import *
from database import Database
from camera_manager import CameraManager
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from zone_checker import ZoneChecker
from alert_system import AlertSystem
from notification import NotificationBot


def show_welcome_screen():
    """Красивый стартовый экран"""


def start_system():
    """Главная функция запуска"""
    
    # 1. Показать приветствие
    show_welcome_screen()
    
    # 2. Загрузить все модули
    db = Database()
    camera = CameraManager()
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    zones = ZoneChecker(ZONES)
    alerts = AlertSystem()
    telegram = NotificationBot(TELEGRAM_TOKEN, TELEGRAM_CHAT_ID)
    
    # 3. Главный цикл (работает постоянно!)
    while True:
        
        # Шаг 1: Получить кадр с камеры
        frame = camera.get_frame()
        
        # Шаг 2: Найти лица на кадре
        faces = detector.detect(frame)
        
        for face in faces:
            
            # Шаг 3: Распознать кто это
            student = recognizer.recognize(face["image"])
            
            if student:
                # Шаг 4: Проверить зону (нарушение?)
                result = zones.check(current_zone, student)
                
                if result["status"] == "VIOLATION":
                    # Шаг 5: ОБРАБОТКА НАРУШЕНИЯ!
                    alerts.handle_violation(student, current_zone, frame)
                    telegram.send_alert(student["name"], current_zone)
                    
                    # Показать красную рамку + текст НАРУШЕНИЕ
                    draw_violation(frame, face, student)
                    
                else:
                    # Нормально — зелёная рамка + имя
                    draw_ok(frame, face, student)
                    
            else:
                # Неизвестный человек!
                draw_unknown(frame, face)
        
        # Показать результат на экране
        display(frame)


if __name__ == "__main__":
    try:
        start_system()
    except KeyboardInterrupt:
        print("\n✅ Система остановлена")