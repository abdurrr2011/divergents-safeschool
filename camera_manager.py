"""
SafeSchool - Camera Manager Module
===================================
Управление камерами.
Для MVP: работа с веб-камерой MacBook.
Потом легко заменить на IP-камеру (RTSP).
"""

import cv2
import time
import threading


class CameraManager:
    """
    Класс для работы с камерами.
    
    Использование:
        cam = CameraManager(source=0)  # 0 = встроенная камера
        cam.start()
        
        while True:
            frame = cam.get_frame()
            if frame:
                # ... обрабатываем кадр ...
            
            if cv2.waitKey(1) == ord('q'):
                break
        
        cam.stop()
    """
    
    def __init__(self, source=0, width=1280, height=720, mirror=True):
        """
        Инициализация камеры.
        
        Args:
            source (int/str): 
                - 0 = встроенная камера (MacBook)
                - 1 = внешняя webcam
                - "rtsp://..." = IP камера (для продакшена)
            width (int): Ширина кадра (1280 HD)
            height (int): Высота кадра (720 HD)
            mirror (bool): Зеркалить как селфи? (True = да)
        """
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror
        
        # Объект камеры OpenCV
        self.camera = None
        
        # Флаги состояния
        self.is_running = False
        self.is_started = False
        
        # Статистика
        self.frame_count = 0
        self.fps = 0.0
        self.last_fps_time = time.time()
        self.fps_frame_count = 0
        
        # Поток для чтения (опционально, для плавности)
        self.read_thread = None
        self.current_frame = None
        self.use_threading = False
        
        print(f"📷 Camera Manager создан: source={source}, {width}x{height}")
    
    def start(self):
        """
        Запуск камеры.
        
        Returns:
            bool: True если камера запустилась, False если ошибка
        """
        if self.is_started:
            print("⚠️ Камера уже запущена!")
            return True
        
        try:
            # Открываем камеру
            self.camera = cv2.VideoCapture(self.source)
            
            if not self.camera.isOpened():
                raise Exception("Не удалось открыть камеру!")
            
            # Настраиваем разрешение
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            
            # Проверяем реальное разрешение
            actual_width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            self.is_running = True
            self.is_started = True
            
            # Сбрасываем счётчики
            self.frame_count = 0
            self.last_fps_time = time.time()
            self.fps_frame_count = 0
            
            print(f"✅ Камера запущена!")
            print(f"   Разрешение: {actual_width}x{actual_height}")
            print(f"   Зеркалирование: {'ВКЛ' if self.mirror else 'ВЫКЛ'}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка запуска камеры: {e}")
            self.is_running = False
            self.is_started = False
            return False
    
    def get_frame(self):
        """
        Получить один кадр с камеры.
        
        Returns:
            numpy.ndarray: Кадр (изображение BGR) или None если ошибка
        """
        if not self.is_running or self.camera is None:
            return None
        
        try:
            # Читаем кадр
            ret, frame = self.camera.read()
            
            if not ret or frame is None:
                return None
            
            # Считаем статистику
            self.frame_count += 1
            self.fps_frame_count += 1
            
            # Обновляем FPS каждую секунду
            current_time = time.time()
            elapsed = current_time - self.last_fps_time
            
            if elapsed >= 1.0:
                self.fps = self.fps_frame_count / elapsed
                self.fps_frame_count = 0
                self.last_fps_time = current_time
            
            # Зеркалируем если нужно (селфи-режим)
            if self.mirror:
                frame = cv2.flip(frame, 1)
            
            return frame
            
        except Exception as e:
            print(f"❌ Ошибка чтения кадра: {e}")
            return None
    
    def get_frame_with_info(self):
        """
        Получить кадр с наложенной информацией (FPS, счётчик).
        Удобно для отладки!
        
        Returns:
            tuple: (frame, info_dict) или (None, None)
        """
        frame = self.get_frame()
        
        if frame is None:
            return None, None
        
        # Информация о кадре
        info = {
            'frame_number': self.frame_count,
            'fps': round(self.fps, 1),
            'resolution': (self.width, self.height),
            'timestamp': time.time()
        }
        
        return frame, info
    
    def draw_info(self, frame, show_fps=True, show_counter=True):
        """
        Нарисовать информацию на кадре (FPS и т.д.).
        
        Args:
            frame: Кадр
            show_fps: Показать FPS?
            show_counter: Показать счётчик кадров?
        
        Returns:
            frame: Кадр с нарисованной информацией
        """
        display = frame.copy()
        h, w = display.shape[:2]
        
        # Тёмная полоска сверху
        cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)
        
        # Текст информации
        y_pos = 28
        x_pos = 10
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        color = (0, 255, 0)  # Зелёный
        
        texts = []
        
        if show_fps:
            texts.append(f"FPS: {self.fps:.1f}")
        
        if show_counter:
            texts.append(f"Frame: {self.frame_count}")
        
        # Рисуем тексты
        for i, text in enumerate(texts):
            cv2.putText(display, text, (x_pos + i * 150, y_pos),
                       font, font_scale, color, 2)
        
        return display
    
    def stop(self):
        """
        Остановка камеры.
        Освобождает ресурсы!
        """
        if not self.is_started:
            return
        
        self.is_running = False
        
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        
        self.is_started = False
        
        print(f"\n📷 Камера остановлена")
        print(f"   Всего кадров обработано: {self.frame_count}")
        print(f"   Средний FPS: {self.fps:.1f}\n")
    
    def take_screenshot(self, save_path="screenshots/", filename=None):
        """
        Сделать скриншот текущего кадра.
        
        Args:
            save_path (str): Папка для сохранения
            filename (str): Имя файла (auto если None)
        
        Returns:
            str: Путь к сохранённому файлу или None
        """
        import os
        
        frame = self.get_frame()
        if frame is None:
            print("❌ Не удалось сделать скриншот")
            return None
        
        # Создаём папку если нет
        os.makedirs(save_path, exist_ok=True)
        
        # Генерируем имя файла
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"
        
        full_path = os.path.join(save_path, filename)
        
        # Сохраняем
        cv2.imwrite(full_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        print(f"📸 Скриншот сохранён: {full_path}")
        return full_path
    
    def record_video(self, duration_seconds=5, output_path="recordings/", 
                     filename=None):
        """
        Записать короткое видео (например, при нарушении).
        
        Args:
            duration_seconds (int): Длительность записи (секунды)
            output_path (str): Папка для сохранения
            filename (str): Имя файла
        
        Returns:
            str: Путь к видеофайлу или None
        """
        import os
        
        if not self.is_running:
            print("❌ Камера не запущена!")
            return None
        
        # Создаём папку
        os.makedirs(output_path, exist_ok=True)
        
        # Имя файла
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"clip_{timestamp}.avi"
        
        full_path = os.path.join(output_path, filename)
        
        # Настройки видео
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(full_path, fourcc, 20.0, (self.width, self.height))
        
        print(f"🎥 Запись видео: {duration_seconds} сек...")
        
        start_time = time.time()
        
        try:
            while (time.time() - start_time) < duration_seconds:
                frame = self.get_frame()
                if frame is not None:
                    out.write(frame)
                
                # Небольшая задержка
                time.sleep(0.03)  # ~30 FPS
                
        finally:
            out.release()
        
        print(f"✅ Видео сохранено: {full_path}")
        return full_path
    
    def get_info(self):
        """
        Получить информацию о камере.
        
        Returns:
            dict: Информация
        """
        return {
            'source': self.source,
            'resolution': (self.width, self.height),
            'is_running': self.is_running,
            'mirror': self.mirror,
            'total_frames': self.frame_count,
            'current_fps': round(self.fps, 2)
        }
    
    def __del__(self):
        """Деструктор — автоматически останавливает камеру"""
        self.stop()


# =============================================================================
# ФУНКЦИЯ ТЕСТИРОВАНИЯ
# =============================================================================

def test_camera():
    """
    Тестирование камеры.
    Запуск: python camera_manager.py
    """
    import sys
    
    print("\n" + "=" * 50)
    print("📷 SafeSchool - Тестирование камеры")
    print("=" * 50 + "\n")
    
    # Создаём менеджер камеры (0 = встроенная камера MacBook)
    cam = CameraManager(
        source=0,           # Встроенная камера
        width=1280,         # HD разрешение
        height=720,
        mirror=True         # Зеркально (как селфи)
    )
    
    # Запускаем
    if not cam.start():
        print("❌ Не удалось запустить камеру!")
        sys.exit(1)
    
    print("\n✅ Камера работает! Смотри в окно.")
    print("   Нажми Q для выхода")
    print("   Нажми S для скриншота\n")
    
    while True:
        # Получаем кадр с инфо
        frame, info = cam.get_frame_with_info()
        
        if frame is None:
            continue
        
        # Рисуем FPS и счётчик
        display = cam.draw_info(frame, show_fps=True, show_counter=True)
        
        # Показываем окно
        cv2.imshow('📷 SafeSchool Camera Test', display)
        
        # Клавиши
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            print("\n👋 Выход по нажатию Q")
            break
        
        elif key == ord('s') or key == ord('S'):
            cam.take_screenshot()
        
        elif key == ord('f') or key == ord('F'):
            # Полный экран
            pass  # TODO: fullscreen mode
    
    # Останавливаем
    cam.stop()
    cv2.destroyAllWindows()
    
    # Итоговая статистика
    info = cam.get_info()
    print("\n📊 Статистика сеанса:")
    print(f"   Всего кадров: {info['total_frames']}")
    print(f"   Средний FPS: {info['current_fps']}")
    print("\n✅ Тест завершён!\n")


# =============================================================================
# ЗАПУСК
# =============================================================================

if __name__ == "__main__":
    test_camera()