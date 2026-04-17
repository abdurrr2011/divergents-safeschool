"""
SafeSchool - Face Recognizer Module
=====================================
Распознавание КТО это (по имени).
Сравнивает лицо с базой данных учеников.
"""

import os
import pickle
import cv2
import face_recognition
import numpy as np
from datetime import datetime


class FaceRecognizer:
    """Класс для распознавания лиц"""
    
    def __init__(self, encodings_file="data/face_encodings.pkl", 
                 photos_dir="data/students_photos/"):
        """
        Инициализация распознавателя.
        
        Args:
            encodings_file: Файл с сохранёнными отпечатками лиц
            photos_dir: Папка с фотографиями учеников
        """
        self.encodings_file = encodings_file
        self.photos_dir = photos_dir
        self.known_encodings = []   # Список известных отпечатков
        self.known_names = []        # Список имён файлов
        self.known_student_ids = []  # ID учеников из БД
        self.is_loaded = False
        
        print("🧠 Face Recognizer инициализирован")
    
    def load_encodings_from_photos(self):
        """
        Загрузка фотографий и создание отпечатков лиц.
        Вызывается один раз при старте.
        
        Берёт все .jpg/.png из папки students_photos/
        Для каждого создаёт цифровой отпечаток (128 чисел)
        """
        print(f"\n📂 Загрузка фото из: {self.photos_dir}")
        
        if not os.path.exists(self.photos_dir):
            print(f"⚠️  Папка не найдена: {self.photos_dir}")
            print("   Добавь своё фото в data/students_photos/aydos.jpg")
            return False
        
        # Находим все фото
        photo_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            photo_files.extend(glob.glob(os.path.join(self.photos_dir, ext)))
        
        if not photo_files:
            print("⚠️  Фото не найдены! Положи .jpg в data/students_photos/")
            return False
        
        print(f"   Найдено фото: {len(photo_files)}")
        
        # Для каждого фото создаём отпечаток
        for photo_path in photo_files:
            try:
                # Загружаем изображение
                image = face_recognition.load_image_file(photo_path)
                
                # Находим лица на фото (должно быть 1 лицо!)
                face_locations = face_recognition.face_locations(image)
                
                if len(face_locations) == 0:
                    print(f"   ⚠️  Лицо не найдено на: {os.path.basename(photo_path)}")
                    continue
                
                if len(face_locations) > 1:
                    print(f"   ⚠️  Найдено несколько лиц на: {os.path.basename(photo_path)} (берём первое)")
                
                # Создаём отпечаток лица
                face_encoding = face_recognition.face_encodings(image, face_locations)[0]
                
                # Сохраняем
                self.known_encodings.append(face_encoding)
                self.known_names.append(os.path.basename(photo_path))
                
                print(f"   ✅ Загружен: {os.path.basename(photo_path)}")
                
            except Exception as e:
                print(f"   ❌ Ошибка загрузки {os.path.basename(photo_path)}: {e}")
        
        self.is_loaded = True
        
        # Сохраняем в кэш (файл)
        self._save_encodings_cache()
        
        print(f"\n✅ Загружено лиц: {len(self.known_encodings)}\n")
        return True
    
    def _save_encodings_cache(self):
        """Сохранить отпечатки в файл (чтобы не пересчитывать каждый раз)"""
        try:
            with open(self.encodings_file, 'wb') as f:
                pickle.dump({
                    'encodings': self.known_encodings,
                    'names': self.known_names
                }, f)
            print(f"💾 Кэш сохранён: {self.encodings_file}")
        except Exception as e:
            print(f"⚠️  Не удалось сохранить кэш: {e}")
    
    def load_encodings_from_cache(self):
        """Загрузить отпечатки из кэша (быстрее!)"""
        if not os.path.exists(self.encodings_file):
            print("⚠️  Кэш не найден, загружаем из фото...")
            return self.load_encodings_from_photos()
        
        try:
            with open(self.encodings_file, 'rb') as f:
                data = pickle.load(f)
            
            self.known_encodings = data['encodings']
            self.known_names = data['names']
            self.is_loaded = True
            
            print(f"✅ Загружено из кэша: {len(self.known_encodings)} лиц")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка чтения кэша: {e}, перезагружаем из фото...")
            return self.load_encodings_from_photos()
    
    def recognize(self, face_image, tolerance=0.6):
        """
        Распознать КТО это.
        
        Args:
            face_image: Изображение лица (обрезанное, RGB)
            tolerance: Точность (0.6 = нормально, меньше = строже)
        
        Returns:
            dict: {'name': имя_файла, 'confidence': уверенность} 
                   или None если неизвестный
        """
        if not self.is_loaded or len(self.known_encodings) == 0:
            return None
        
        try:
            # Создаём отписк лица которое увидели
            unknown_encoding = face_recognition.face_encodings(face_image)
            
            if len(unknown_encoding) == 0:
                return None
            
            unknown_encoding = unknown_encoding[0]
            
            # Сравниваем со всеми известными
            matches = face_recognition.compare_faces(
                self.known_encodings, 
                unknown_encoding, 
                tolerance=tolerance
            )
            
            # Находим лучшее совпадение
            face_distances = face_recognition.face_distance(self.known_encodings, unknown_encoding)
            best_match_index = np.argmin(face_distances)
            best_distance = face_distances[best_match_index]
            
            # Если совпало (distance < tolerance значит похоже)
            if matches[best_match_index]:
                confidence = 1 - best_distance  # 0-1, чем больше тем увереннее
                
                return {
                    'name': self.known_names[best_match_index],  # "aydos.jpg"
                    'confidence': confidence,
                    'distance': best_distance
                }
            else:
                return None  # Неизвестный
                
        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")
            return None
    
    def get_student_name(self, recognition_result):
        """
        Получить читаемое имя из результата.
        
        Args:
            recognition_result: результат метода recognize()
        
        Returns:
            str: Имя файла или "Неизвестный"
        """
        if recognition_result is None:
            return "Неизвестный"
        
        # Из "aydos.jpg" делаем "aydos"
        name_with_ext = recognition_result['name']
        name = os.path.splitext(name_with_ext)[0]
        
        # Уверенность в процентах
        confidence_pct = recognition_result['confidence'] * 100
        
        return f"{name} ({confidence_pct:.0f}%)"


def test_face_recognizer():
    """
    Тестирование распознавания.
    Должно узнать тебя по имени!
    """
    import sys
    import cv2
    
    print("\n" + "=" * 60)
    print("🧠 SafeSchool - Face Recognizer Test")
    print("=" * 60 + "\n")
    
    # 1. Инициализация
    recognizer = FaceRecognizer()
    
    # 2. Загрузка базы (твои фото!)
    print("📸 Шаг 1: Загрузка базы учеников...\n")
    if not recognizer.load_encodings_from_photos():
        print("\n❌ ОШИБКА: Нет фото в data/students_photos/")
        print("   Сделай:")
        print("   1. Сфоткай себя анфас")
        print("   2. Назови aydos.jpg")
        print("   3. Положи в data/students_photos/")
        print("\n   Попробуй снова!")
        return
    
    # 3. Открываем камеру
    print("📹 Шаг 2: Запуск камеры...\n")
    cam = cv2.VideoCapture(0)
    
    if not cam.isOpened():
        print("❌ Камера не открылась!")
        return
    
    print("✅ Смотри в камеру!")
    print("   Программа попытается узнать тебя...")
    print("   Нажми Q для выхода\n")
    
    while True:
        ret, frame = cam.read()
        if not ret:
            continue
        
        # Конвертируем в RGB (face_recognition хочет RGB!)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Находим лицо
        face_locations = face_recognition.face_locations(rgb_frame)
        
        # Рисуем
        display = frame.copy()
        
        if len(face_locations) > 0:
            top, right, bottom, left = face_locations[0]
            
            # Вырезаем лицо
            face_image = rgb_frame[top:bottom, left:right]
            
            # Распознаём!
            result = recognizer.recognize(face_image)
            
            if result:
                name = recognizer.get_student_name(result)
                color = (0, 255, 0)  # Зелёный = узнал!
                label = f"✅ {name}"
                
                # Рамка
                cv2.rectangle(display, (left, top), (right, bottom), color, 3)
                
                # Подложка под текст
                cv2.rectangle(display, (left, bottom), (right, bottom+30), color, -1)
                
                # Текст
                cv2.putText(display, label, (left+5, bottom+22),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # В консоль тоже
                print(f"🎉 Распознан: {name}")
            else:
                color = (0, 165, 255)  # Оранжевый = не знает
                label = "❓ Неизвестный"
                
                cv2.rectangle(display, (left, top), (right, bottom), color, 2)
                cv2.rectangle(display, (left, bottom), (right, bottom+25), color, -1)
                cv2.putText(display, label, (left+5, bottom+18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            cv2.putText(display, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Face Recognition Test', display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    print("\n✅ Тест завершён!\n")


if __name__ == "__main__":
    test_face_recognizer()