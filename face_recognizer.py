"""
SafeSchool - Face Recognizer Module (INSIGHTFACE VERSION)
=========================================================
Распознавание КТО это по имени.
Использует InsightFace ArcFace (современная нейросеть).
Точность: ~99.5%
Не требует обучения! Только сравнение embedding'ов.
"""

import os
import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis


class FaceRecognizer:
    """
    Класс для распознавания лиц (КТО это?).
    
    Как работает:
    1. Загружаем фото учеников → получаем embeddings (512 чисел)
    2. При новой детекции → сравниваем с базой
    3. Если сходство > порога → УЗНАН!
    
    Преимущества перед OpenCV LBPH:
    - Не нужно обучать модель!
    - Точность 99.5% vs 70%
    - Работает с поворотами, очками, светом
    - Меньше кода!
    """
    
    def __init__(self, photos_dir="data/students_photos/", 
                 model_name="buffalo_l",
                 threshold=0.4,
                 encoding_file="data/face_encodings.pkl"):
        """
        Инициализация распознавателя.
        
        Args:
            photos_dir (str): Папка с фото учеников
            model_name (str): Модель InsightFace
            threshold (float): Порог узнавания (0.3-0.6)
                - 0.3 = очень строго (много Unknown)
                - 0.4 = нормально (рекомендуется!)
                - 0.6 = мягко (может ошибаться)
            encoding_file (str): Файл для сохранения embedding'ов
        """
        self.photos_dir = photos_dir
        self.threshold = threshold
        self.encoding_file = encoding_file
        self.model_name = model_name
        
        # База известных лиц
        self.known_names = []       # Имена ["Ахмет", "Рахат", ...]
        self.known_encodings = []   # Embeddings [[512 чисел], ...]
        self.known_metadata = []    # Доп. инфо [класс, путь к фото]
        
        # InsightFace детектор (для получения embedding'ов)
        print(f"🧠 Загрузка Face Recognizer (InsightFace: {model_name})...")
        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=-1, det_size=(640, 640))  # CPU
        
        self.is_loaded = False
        
        print("✅ Face Recognizer инициализирован")
    
    def load_training_data(self, force_reload=False):
        """
        Загрузка базы учеников из фото.
        
        Для каждого фото в папке:
        1. Находит лицо
        2. Получает embedding (512 чисел)
        3. Сохраняет в базу
        
        Args:
            force_reload (bool): Принудительно перезагрузить?
        
        Returns:
            bool: True если успешно
        """
        # Пробуем загрузить из кэша (быстрее!)
        if not force_reload and os.path.exists(self.encoding_file):
            try:
                return self._load_encodings_from_cache()
            except Exception as e:
                print(f"⚠️  Кэш повреждён, перезагружаем: {e}")
        
        print(f"\n📂 Загрузка фото из: {self.photos_dir}")
        
        # Проверяем папку
        if not os.path.exists(self.photos_dir):
            print(f"❌ Папка не найдена: {self.photos_dir}")
            print(f"   Создай папку и положи туда фото!")
            return False
        
        # Ищем все фото
        photo_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            import glob
            photo_files.extend(glob.glob(os.path.join(self.photos_dir, ext)))
        
        if not photo_files:
            print("⚠️  Фото не найдены!")
            print(f"   Положи фото в: {self.photos_dir}")
            print(f"   Форматы: .jpg, .jpeg, .png")
            return False
        
        print(f"   Найдено файлов: {len(photo_files)}\n")
        
        # Очищаем базу
        self.known_names = []
        self.known_encodings = []
        self.known_metadata = []
        
        success_count = 0
        
        for photo_path in photo_files:
            try:
                result = self._process_student_photo(photo_path)
                if result:
                    success_count += 1
            except Exception as e:
                print(f"   ❌ Ошибка {os.path.basename(photo_path)}: {e}")
        
        if success_count == 0:
            print("\n❌ Не удалось обработать ни одного фото!")
            return False
        
        self.is_loaded = True
        
        # Сохраняем в кэш (чтобы не пересчитывать!)
        self._save_encodings_to_cache()
        
        # Показываем базу
        self._print_database()
        
        print(f"\n✅ База загружена: {success_count} учеников!\n")
        return True
    
    def _process_student_photo(self, photo_path):
        """
        Обработать одно фото ученика.
        
        Args:
            photo_path: Путь к фото
        
        Returns:
            bool: True если успешно
        """
        # Получаем имя из имени файла
        filename = os.path.basename(photo_path)
        name = os.path.splitext(filename)[0]  # "[redacted]" → "Abdu"
        
        # Загружаем изображение
        image = cv2.imread(photo_path)
        if image is None:
            print(f"   ❌ Не могу прочитать: {filename}")
            return False
        
        # Находим лицо через InsightFace
        faces = self.app.get(image)
        
        if len(faces) == 0:
            print(f"   ⚠️  Лицо не найдено: {filename}")
            return False
        
        if len(faces) > 1:
            print(f"   ⚠️  Найдено несколько лиц ({len(faces)}), беру первое: {filename}")
        
        # Берём первое лицо
        face = faces[0]
        embedding = face.embedding  # 512 чисел!
        
        # Добавляем в базу
        self.known_names.append(name)
        self.known_encodings.append(embedding)
        self.known_metadata.append({
            'photo_path': photo_path,
            'confidence': face.det_score
        })
        
        print(f"   ✅ Загружен: {name} (embedding: {len(embedding)} чисел)")
        return True
    
    def recognize(self, face_image_or_embedding):
        """
        Распознать лицо - узнать КТО это.
        
        Args:
            face_image_or_embedding: 
                - numpy.ndarray (изображение лица) ИЛИ
                - numpy.ndarray (уже готовый embedding 512 чисел)
        
        Returns:
            dict: {
                'name': str ('Ахмет' или 'Unknown'),
                'confidence': float (0.0 - 1.0),
                'distance': float (меньше = похожее),
                'is_known': bool
            }
            или None если ошибка
        """
        if not self.is_loaded or len(self.known_encodings) == 0:
            print("❌ База не загружена!")
            return None
        
        try:
            # Если передали изображение - получаем embedding
            if isinstance(face_image_or_embedding, np.ndarray):
                if len(face_image_or_embedding.shape) >= 2:
                    # Это изображение (H, W, C)
                    embedding = self._get_embedding_from_image(face_image_or_embedding)
                else:
                    # Это уже embedding (512,)
                    embedding = face_image_or_embedding
            else:
                return None
            
            if embedding is None:
                return None
            
            # Ищем лучшее совпадение
            best_match = self._find_best_match(embedding)
            
            return best_match
            
        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _get_embedding_from_image(self, face_image):
        """Получить embedding из изображения лица"""
        faces = self.app.get(face_image)
        
        if len(faces) == 0:
            return None
        
        return faces[0].embedding
    
    def _find_best_match(self, unknown_embedding):
        """
        Найти лучшее совпадение среди базы.
        
        Args:
            unknown_embedding: Embedding неизвестного (512 чисел)
        
        Returns:
            dict: Результат распознавания
        """
        best_distance = float('inf')
        best_idx = -1
        
        for idx, known_encoding in enumerate(self.known_encodings):
            # Косинусное расстояние
            distance = self._cosine_distance(unknown_embedding, known_encoding)
            
            if distance < best_distance:
                best_distance = distance
                best_idx = idx
        
        # Проверяем порог
        is_known = best_distance < self.threshold
        confidence = max(0.0, 1.0 - best_distance)
        
        if is_known and best_idx >= 0:
            name = self.known_names[best_idx]
        else:
            name = "Unknown"
        
        return {
            'name': name,
            'confidence': confidence,
            'distance': best_distance,
            'is_known': is_known,
            'match_index': best_idx if is_known else -1
        }
    
    @staticmethod
    def _cosine_distance(embedding1, embedding2):
        """
        Косинусное расстояние между двумя embedding'ами.
        Стандарт для InsightFace/ArcFace!
        
        Returns:
            float: 0 = идентичны, 1 = полностью разные, >1 = разные
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 1.0
        
        cosine_similarity = dot_product / (norm1 * norm2)
        distance = 1.0 - cosine_similarity
        
        return distance
    
    def get_student_name(self, recognition_result):
        """
        Получить красивое имя для отображения.
        
        Args:
            recognition_result: dict от recognize()
        
        Returns:
            str: "Имя (95%)" или "Unknown"
        """
        if recognition_result is None:
            return "Unknown"
        
        name = recognition_result['name']
        conf = recognition_result['confidence'] * 100
        
        return f"{name} ({conf:.0f}%)"
    
    def add_student(self, photo_path, name=None):
        """
        Добавить нового ученика в базу (без перезагрузки всей базы!).
        
        Args:
            photo_path: Путь к фото
            name: Имя (если None - из имени файла)
        
        Returns:
            bool: True если успешно
        """
        if name is None:
            name = os.path.splitext(os.path.basename(photo_path))[0]
        
        try:
            image = cv2.imread(photo_path)
            if image is None:
                return False
            
            faces = self.app.get(image)
            if len(faces) == 0:
                return False
            
            embedding = faces[0].embedding
            
            self.known_names.append(name)
            self.known_encodings.append(embedding)
            self.known_metadata.append({'photo_path': photo_path})
            
            # Обновляем кэш
            self._save_encodings_to_cache()
            
            print(f"✅ Ученик добавлен: {name}")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка добавления: {e}")
            return False
    
    def remove_student(self, name):
        """Удалить ученика из базы"""
        if name in self.known_names:
            idx = self.known_names.index(name)
            self.known_names.pop(idx)
            self.known_encodings.pop(idx)
            self.known_metadata.pop(idx)
            self._save_encodings_to_cache()
            print(f"🗑️ Ученик удалён: {name}")
            return True
        return False
    
    def _save_encodings_to_cache(self):
        """Сохранить embedding'ы в файл (для быстрой загрузки)"""
        data = {
            'names': self.known_names,
            'encodings': self.known_encodings,
            'metadata': self.known_metadata
        }
        
        os.makedirs(os.path.dirname(self.encoding_file), exist_ok=True)
        
        with open(self.encoding_file, 'wb') as f:
            pickle.dump(data, f)
    
    def _load_encodings_from_cache(self):
        """Загрузить embedding'ы из файла"""
        with open(self.encoding_file, 'rb') as f:
            data = pickle.load(f)
        
        self.known_names = data['names']
        self.known_encodings = data['encodings']
        self.known_metadata = data.get('metadata', [])
        self.is_loaded = True
        
        print(f"✅ База загружена из кэша: {len(self.known_names)} учеников")
        self._print_database()
        return True
    
    def _print_database(self):
        """Показать базу учеников"""
        print(f"\n📚 БАЗА УЧЕНИКОВ ({len(self.known_names)} человек):")
        print("-" * 40)
        for i, name in enumerate(self.known_names):
            meta = self.known_metadata[i] if i < len(self.known_metadata) else {}
            photo = meta.get('photo_path', 'N/A')
            print(f"   {i+1}. {name}")
        print("-" * 40)
    
    def get_info(self):
        """Информация о распознавателе"""
        return {
            'model': f'InsightFace {self.model_name}',
            'total_students': len(self.known_names),
            'threshold': self.threshold,
            'is_loaded': self.is_loaded
        }


def test_face_recognizer():
    """
    Тестирование распознавания InsightFace.
    Запуск: python face_recognizer.py
    """
    import sys
    
    print("\n" + "=" * 60)
    print("🧠 SafeSchool - Face Recognizer Test (INSIGHTFACE)")
    print("=" * 60 + "\n")
    
    recognizer = FaceRecognizer(
        photos_dir="data/students_photos/",
        threshold=0.4
    )
    
    print("📸 Шаг 1: Загрузка базы...\n")
    if not recognizer.load_training_data():
        print("\n💡 Советы:")
        print("   1. Создай папку: data/students_photos/")
        print("   2. Положи туда свои фото:")
        print("      data/students_photos/[redacted]")
        print("      data/students_photos/Rahat.jpg")
        print("   3. Запусти снова!\n")
        return
    
    print("📹 Шаг 2: Камера...\n")
    cam = cv2.VideoCapture(0)
    
    if not cam.isOpened():
        print("❌ Камера!")
        return
    
    print("✅ Смотри в камеру!")
    print("   ЗЕЛЁНЫЙ = Узнан")
    print("   КРАСНЫЙ = Неизвестный")
    print("   Нажми Q для выхода\n")
    
    skip = 0
    import time 
    fps_time = 0
    fps_count = 0
    while True:
        ret, frame = cam.read()
        fps_count += 1
        if time.time() - fps_time >= 1.0:
            print(f"\rFPS: {fps_count}", end='')
            fps_count = 0
            fps_time = time.time()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)  # Зеркало
        
        # Детектируем лица
        faces = recognizer.app.get(frame)
        
        display = frame.copy()
        
        if len(faces) > 0:
            skip += 1
            if skip % 5 != 0:
                continue
            face = faces[0]
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            
            # Распознаем!
            result = recognizer.recognize(face.embedding)
            
            if result and result['is_known']:
                name = recognizer.get_student_name(result)
                color = (0, 255, 0)  # Зелёный
                label = f"RECOGNIZED: {name}"
                
                print(f"\r🎉 {name}", end='')
            else:
                color = (0, 0, 255)  # Красный
                label = "UNKNOWN"
                print(f"\r❓ Unknown (dist: {result['distance']:.3f})", end='')
            
            # Рисуем
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(display, (x1, y2), (x2, y2+30), color, -1)
            cv2.putText(display, label, (x1+5, y2+22),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        else:
            cv2.putText(display, "No face", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        cv2.imshow('🔍 InsightFace Recognition', display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    info = recognizer.get_info()
    print(f"\n📊 Статистика:")
    print(f"   Модель: {info['model']}")
    print(f"   Учеников в базе: {info['total_students']}")
    print("✅ Тест завершён!\n")


if __name__ == "__main__":
    test_face_recognizer()