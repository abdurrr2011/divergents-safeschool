# Обрабатывает нарушения:

class AlertSystem:
    
    def handle_violation(student, zone, camera_frame):
        """
        При нарушении:
        1. Сохраняет скриншот
        2. Записывает в базу
        3. Отправляет уведомление
        4. Возвращает результат для отображения
        """
        
    def save_screenshot(frame, folder="alerts/"):
        """Сохранить фото момента нарушения"""
        
    def create_violation_record(student, zone, screenshot_path):
        """Создать запись о нарушении в БД"""