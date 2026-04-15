"""
SafeSchool - Camera Manager Module
===================================
Работа с камерами (веб-камеры и IP-камеры).
Получение видеопотока и кадров.
"""

import cv2
import time
import threading
from config import CAMERAS, DEBUG


class CameraManager:
    """
    Класс для управления камерами.
    
    Поддерживает:
    - Веб-камеры (для тестов/MVP)
    - IP-камеры по RTSP (для продакшена)
    """
    
    def __init__(self, camera_id="WEBCAM"):
        """
        Инициализация камеры.
        
        Args:
            camera_id (str): ID камеры из config.CAMERAS (например "WEBCAM", "CAM-01")
        """
        self.camera_id = camera_id
        self.camera = None
        self.is_running = False
        self.current_frame = None
        self.lock = threading.Lock()
        
        # Получаем настройки камеры из конфига
        if camera_id in CAMERAS:
            self.camera_config = CAMERAS[camera_id]
            self.camera_name = self.camera_config['name']
        else:
            self.camera_config = None
            self.camera_name = f"Камера {camera_id}"
        
        print(f"📹 Инициализация камеры: {self.camera_name}")
    
    def start(self):
        """
        Запуск камеры.
        
        Returns:
            bool: True если успешно, False если ошибка
        """
        try:
            # Определяем источник видео
            source = self._get_video_source()
            
            # Откываем камеру через OpenCV
            self.camera = cv2.VideoCapture(source)
            
            # Проверяем что камера открылась
            if not self.camera.isOpened():
                print(f"❌ Не удалось открыть камеру: {self.camera_name}")
                return False
            
            # Настраиваем разрешение (опционально)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Небольшая пауза чтобы камера инициализировалась
            time.sleep(0.5)
            
            self.is_running = True
            print(f"✅ Камера запущена: {self.camera_name}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка запуска камеры: {e}")
            return False
    
    def _get_video_source(self):
        """
        Определение источника видео (веб-камера или RTSP).
        
        Returns:
            int или str: 0 для веб-камеры или URL для IP-камеры
        """
        # Если в конфиге указано использовать веб-камеру
        if DEBUG.get('use_webcam', False):
            print("📷 Режим: ВЕБ-КАМЕРА (тестовый)")
            return 0  # 0 = первая доступная веб-камера
        
        # Если есть RTSP URL в конфиге
        if self.camera_config and self.camera_config.get('rtsp_url'):
            rtsp_url = self.camera_config['rtsp_url']
            print(f"🌐 Режим: IP-КАМЕРА ({rtsp_url[:50]}...)")
            return rtsp_url
        
        # По умолчанию - веб-камера
        print("⚠️  Конфиг не найден, используем веб-камеру")
        return 0
    
    def get_frame(self):
        """
        Получение одного кадра с камеры.
        
        Returns:
            numpy.ndarray: Кадр (изображение) или None если ошибка
        """
        if not self.is_running or self.camera is None:
            return None
        
        with self.lock:
            ret, frame = self.camera.read()
            
            if ret:
                self.current_frame = frame
                return frame
            else:
                print("⚠️  Не удалось получить кадр с камеры")
                return None
    
    def get_frame_rgb(self):
        """
        Получение кадра в RGB формате (нужно для face_recognition).
        
        OpenCV использует BGR, а face_recognition хочет RGB.
        
        Returns:
            numpy.ndarray: Кадр в RGB формате
        """
        frame = self.get_frame()
        
        if frame is not None:
            # Конвертируем BGR → RGB
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return None
    
    def show_preview(self, window_name="SafeSchool - Camera Preview"):
        """
        Показать окно с превью камеры (для отладки).
        
        Args:
            window_name (str): Название окна
        
        Note:
            Нажмите 'q' чтобы закрыть окно
        """
        if not DEBUG.get('show_video_window', False):
            print("ℹ️  Предпросмотр отключён в настройках")
            return
        
        print(f"▶️  Открыто окно предпросмотра (нажмите 'q' для закрытия)")
        
        while self.is_running:
            frame = self.get_frame()
            
            if frame is not None:
                # Добавляем информацию на кадр
                display_frame = self._add_info_overlay(frame)
                
                # Показываем
                cv2.imshow(window_name, display_frame)
                
                # Проверяем нажатие клавиш
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):  # Q = выход
                    break
                elif key == ord('s'):  # S = сохранить скриншот
                    self._save_screenshot(frame)
                elif key == ord(' '):  # Пробел = пауза
                    print("⏸️  Пауза (нажмите любую клавишу для продолжения)")
                    cv2.waitKey(0)
            
            time.sleep(0.03)  # ~30 FPS
        
        cv2.destroyWindow(window_name)
        print("⏹️  Окно предпросмотра закрыто")
    
    def _add_info_overlay(self, frame):
        """
        Добавление текстовой информации на кадр.
        
        Args:
            frame: Кадр
        
        Returns:
            Кадр с наложенным текстом
        """
        import datetime
        
        # Создаем копию чтобы не менять оригинал
        display = frame.copy()
        
        # Время
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(display, timestamp, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Название камеры
        cv2.putText(display, f"Camera: {self.camera_name}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # ID камеры
        cv2.putText(display, f"ID: {self.camera_id}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Разрешение
        height, width = frame.shape[:2]
        cv2.putText(display, f"Res: {width}x{height}", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        return display
    
    def _save_screenshot(self, frame):
        """Сохранение скриншота."""
        import os
        from datetime import datetime
        
        filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join("data", "screenshots", filename)
        
        # Создаем папку если нет
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        cv2.imwrite(filepath, frame)
        print(f"📸 Скриншот сохранён: {filepath}")
    
    def capture_photo(self, save_path=None):
        """
        Сделать одно фото и сохранить.
        
        Args:
            save_path (str): Путь для сохранения (если None - автоимя)
        
        Returns:
            str: Путь к сохранённому фото или None
        """
        frame = self.get_frame()
        
        if frame is None:
            print("❌ Не удалось сделать фото")
            return None
        
        # Генерируем имя файла если не указано
        if save_path is None:
            import os
            from datetime import datetime
            
            os.makedirs("data/captures", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"data/captures/capture_{timestamp}.jpg"
        
        # Сохраняем
        success = cv2.imwrite(save_path, frame)
        
        if success:
            print(f"📸 Фото сохранено: {save_path}")
            return save_path
        else:
            print("❌ Ошибка сохранения фото")
            return None
    
    def stop(self):
        """
        Остановка камеры.
        """
        self.is_running = False
        
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            print(f"⏹️ Камера остановлена: {self.camera_name}")
    
    def __del__(self):
        """Деструктор - автоматически закрывает камеру при удалении объекта"""
        self.stop()


# =============================================================================
# ФУНКЦИЯ ДЛЯ ТЕСТИРОВАНИЯ
# =============================================================================

def test_camera():
    """
    Тестирование камеры.
    Запускается напрямую: python camera_manager.py
    """
    import sys
    
    print("\n" + "=" * 50)
    print("🎥 SafeSchool - Тестирование камеры")
    print("=" * 50 + "\n")
    
    # Создаём менеджер камеры
    cam = CameraManager(camera_id="WEBCAM")
    
    # Запускаем
    if not cam.start():
        print("❌ Не удалось запустить камеру!")
        print("\nВозможные причины:")
        print("  1. Веб-камера отключена или занята другой программой")
        print("  2. Нет прав доступа к камере")
        print("  3. Камера не подключена (для ноутбуков проверь что она включена)")
        sys.exit(1)
    
    print("\n✅ Камера работает! Что делать дальше:")
    print("  • Нажми 'q' - закрыть окно")
    print("  • Нажми 's' - сохранить скриншот")
    print("  • Нажми 'Пробел' - пауза\n")
    
    # Показываем превью
    cam.show_preview()
    
    # Останавливаем
    cam.stop()
    
    print("\n✅ Тестирование завершено!\n")


# =============================================================================
# ЗАПУСК ТЕСТА ПРИ ПРЯМОМ ВЫЗОВЕ
# =============================================================================

if __name__ == "__main__":
    test_camera()