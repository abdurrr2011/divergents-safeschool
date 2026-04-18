"""
SafeSchool - Face Recognizer Module (OpenCV Version)
=====================================================
Распознавание КТО это по имени.
Использует OpenCV LBPH (не требует dlib!)
"""

import os
import cv2
import numpy as np
import glob


class FaceRecognizer:
    """Класс для распознавания лиц через OpenCV"""
    
    def __init__(self, photos_dir="data/students_photos/"):
        self.photos_dir = photos_dir
        self.model = None
        self.labels_dict = {}
        self.is_loaded = False
        
        print("🧠 Face Recognizer инициализирован (OpenCV LBPH)")
    
    def load_training_data(self):
        """Загрузка фото и обучение модели"""
        print(f"\n📂 Загрузка фото из: {self.photos_dir}")
        
        if not os.path.exists(self.photos_dir):
            print(f"⚠️  Папка не найдена!")
            return False
        
        photo_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            photo_files.extend(glob.glob(os.path.join(self.photos_dir, ext)))
        
        if not photo_files:
            print("⚠️  Фото не найдены!")
            return False
        
        print(f"   Найдено фото: {len(photo_files)}")
        
        faces = []
        labels = []
        label_id = 0
        
        for photo_path in photo_files:
            try:
                image = cv2.imread(photo_path)
                if image is None:
                    continue
                
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                
                face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
                faces_detected = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )
                
                if len(faces_detected) == 0:
                    print(f"   ⚠️  Лицо не найдено: {os.path.basename(photo_path)}")
                    continue
                
                x, y, w, h = faces_detected[0]
                face_roi = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (100, 100))
                
                faces.append(face_resized)
                labels.append(label_id)
                
                name = os.path.splitext(os.path.basename(photo_path))[0]
                self.labels_dict[label_id] = name
                
                print(f"   ✅ Загружен: {name}")
                label_id += 1
                
            except Exception as e:
                print(f"   ❌ Ошибка: {e}")
        
        if len(faces) == 0:
            print("❌ Не удалось загрузить лица!")
            return False
        
        print("\n🎓 Обучение модели...")
        self.model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=200.0)
        self.model.train(faces, np.array(labels))
        self.is_loaded = True
        
        print(f"✅ Модель обучена на {len(faces)} лицах!\n")
                # ОТЛАДКА: покажем что в базе
        print(f"\n📚 В БАЗЕ:")
        for lid, lname in self.labels_dict.items():
            print(f"   ID {lid}: {lname}")
        return True
    
    def recognize(self, face_image):
        """Распознавание С ОТЛАДКОЙ"""
        if not self.is_loaded or self.model is None:
            print("❌ Модель не загружена!")
            return None
        try:
            # Показываем размер лица которое видим
             print(f"🔍 Распознаю лицо размера: {face_image.shape}")
             face_resized = cv2.resize(face_image, (100, 100))
             label_id, confidence = self.model.predict(face_resized)
             # ОТЛАДКА: показываем что выдала модель 
             print(f"   📊 Результат модели: ID={label_id}, confidence={confidence:.1f}")
             print(f"   📋 Порог (threshold): 100.0")
             print(f"   ✅ Если confidence < 100 → это ЗНАКОМЫЙ")
             if confidence < 150:  # Увеличил порог до 150!
                 name = self.labels_dict.get(label_id, f"ID_{label_id}")
                 confidence_pct = max(0, (150 - confidence) / 150 * 100)
                 print(f"   🎉 УЗНАН! name={name}, conf={confidence_pct:.0f}%")
                 return {'name': name, 'confidence': confidence_pct / 100}
             else:
                 print(f"   ❌ НЕИЗВЕСТНЫЙ (confidence {confidence:.1f} >= 150)")
                 return None
             
        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_student_name(self, recognition_result):
        """Получить читаемое имя"""
        if recognition_result is None:
            return "UNKNOWN"  # Было "❓ Неизвестный"
        name = recognition_result['name']
        conf = recognition_result['confidence'] * 100
        return f"{name} ({conf:.0f}%)"  # Без эмодзи и кириллицы!


def test_face_recognizer():
    """Тестирование распознавания"""
    import sys
    
    print("\n" + "=" * 60)
    print("🧠 SafeSchool - Face Recognizer Test (OpenCV)")
    print("=" * 60 + "\n")
    
    recognizer = FaceRecognizer()
    
    print("📸 Шаг 1: Загрузка базы...\n")
    if not recognizer.load_training_data():
        print("\n❌ Ошибка: Нет фото!")
        print("   Положи: data/students_photos/[redacted]")
        return
    
    print("📹 Шаг 2: Камера...\n")
    cam = cv2.VideoCapture(0)
    
    if not cam.isOpened():
        print("❌ Камера!")
        return
    
    print("✅ Смотри в камеру! Нажми Q для выхода\n")
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    while True:
        ret, frame = cam.read()
        if not ret:
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        display = frame.copy()
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            result = recognizer.recognize(face_roi)
            
            if result:
                name = recognizer.get_student_name(result)
                color = (0, 255, 0)
                label = f"RECOGNIZED: {name}"
                
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 3)
                cv2.rectangle(display, (x, y+h), (x+w, y+h+30), color, -1)
                cv2.putText(display, label, (x+5, y+h+22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                print(f"🎉 Распознан: {name}")
            else:
                color = (0, 165, 255)
                label = "UNKNOWN"
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(display, (x, y+h), (x+w, y+h+25), color, -1)
                cv2.putText(display, label, (x+5, y+h+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        else:
            cv2.putText(display, "No face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        cv2.imshow('Recognition', display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    print("\n✅ Тест завершён!\n")


if __name__ == "__main__":
    test_face_recognizer()