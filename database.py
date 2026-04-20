"""
SafeSchool - Database Module
=============================
Работа с базой данных SQLite.
Хранение информации об учениках, нарушениях и логе доступа.
"""

import sqlite3
import os
import pickle
from datetime import datetime, timedelta


class Database:
    """Класс для работы с базой данных SafeSchool."""

    def __init__(self, db_path="data/safeschool.db"):
        """
        Инициализация базы данных.

        Args:
            db_path: Путь к файлу базы данных.
        """
        self.db_path = db_path
        self.connection = None

        # Создаём папку для БД, если её нет
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        # Подключаемся к БД
        if not self.connect():
            raise RuntimeError(f"Не удалось подключиться к базе данных: {db_path}")

        # Создаём таблицы
        self.create_tables()

        print(f"[OK] База данных подключена: {self.db_path}")

    def connect(self):
        """Подключение к базе данных."""
        try:
            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row
            return True
        except Exception as e:
            print(f"[ERROR] Ошибка подключения к БД: {e}")
            return False

    def close(self):
        """Закрытие соединения с базой данных."""
        if self.connection:
            self.connection.close()
            self.connection = None
            print("[OK] База данных закрыта")

    def create_tables(self):
        """Создание таблиц (если их нет). Вызывается при инициализации."""
        cursor = self.connection.cursor()

        # ========================================
        # ТАБЛИЦА: УЧЕНИКИ (students)
        # ========================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                class_name TEXT,
                photo_path TEXT UNIQUE,
                face_encoding BLOB,
                status TEXT DEFAULT 'student',
                is_active BOOLEAN DEFAULT 1,
                added_date TEXT DEFAULT CURRENT_TIMESTAMP,
                last_seen TEXT
            )
        ''')

        # ========================================
        # ТАБЛИЦА: НАРУШЕНИЯ (incidents_log)
        # ========================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS incidents_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                student_name TEXT,
                student_class TEXT,
                camera_id TEXT,
                zone_type TEXT,
                zone_name TEXT,
                timestamp TEXT,
                photo_evidence TEXT,
                alert_sent BOOLEAN DEFAULT 0,
                resolved BOOLEAN DEFAULT 0,
                resolved_by TEXT,
                resolved_at TEXT,
                notes TEXT
            )
        ''')

        # ========================================
        # ТАБЛИЦА: ЛОГ ДОСТУПА (access_log)
        # ========================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS access_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                student_name TEXT,
                camera_id TEXT,
                zone_type TEXT,
                timestamp TEXT,
                action TEXT
            )
        ''')

        self.connection.commit()
        print("[OK] Таблицы созданы (или уже существуют)")

    # =========================================================================
    # МЕТОДЫ ДЛЯ РАБОТЫ С УЧЕНИКАМИ
    # =========================================================================

    def add_student(self, first_name, last_name, class_name, photo_path,
                    status='student'):
        """
        Добавление нового ученика/учителя в базу данных.

        Args:
            first_name: Имя.
            last_name: Фамилия.
            class_name: Класс (например "9A").
            photo_path: Путь к файлу фото.
            status: Роль — 'student' или 'teacher'.

        Returns:
            ID добавленного ученика или None при ошибке.
        """
        cursor = self.connection.cursor()

        try:
            cursor.execute('''
                INSERT INTO students
                (first_name, last_name, class_name, photo_path, status, added_date)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (first_name, last_name, class_name, photo_path, status,
                  datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

            self.connection.commit()

            student_id = cursor.lastrowid
            print(f"[OK] Ученик добавлен: {first_name} {last_name} (ID: {student_id})")
            return student_id

        except Exception as e:
            print(f"[ERROR] Ошибка добавления ученика: {e}")
            return None

    def get_all_students(self, active_only=True):
        """
        Получение списка всех учеников.

        Args:
            active_only: Только активных (True по умолчанию).

        Returns:
            Список словарей с данными учеников.
        """
        cursor = self.connection.cursor()

        if active_only:
            cursor.execute('SELECT * FROM students WHERE is_active = 1')
        else:
            cursor.execute('SELECT * FROM students')

        return [dict(row) for row in cursor.fetchall()]

    def get_student_by_id(self, student_id):
        """
        Поиск ученика по ID.

        Args:
            student_id: ID ученика.

        Returns:
            Словарь с данными или None.
        """
        cursor = self.connection.cursor()
        cursor.execute('SELECT * FROM students WHERE id = ?', (student_id,))
        row = cursor.fetchone()

        return dict(row) if row else None

    def get_student_by_name(self, first_name, last_name):
        """
        Поиск ученика по имени и фамилии.

        Args:
            first_name: Имя.
            last_name: Фамилия.

        Returns:
            Словарь с данными или None.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'SELECT * FROM students WHERE first_name = ? AND last_name = ? AND is_active = 1',
            (first_name, last_name)
        )
        row = cursor.fetchone()

        return dict(row) if row else None

    def update_face_encoding(self, student_id, encoding):
        """
        Сохранение цифрового отпечатка лица ученика.

        Args:
            student_id: ID ученика.
            encoding: Массив из 512 чисел (numpy.ndarray, InsightFace embedding).
        """
        encoding_bytes = pickle.dumps(encoding)

        cursor = self.connection.cursor()
        cursor.execute(
            'UPDATE students SET face_encoding = ? WHERE id = ?',
            (encoding_bytes, student_id)
        )

        self.connection.commit()
        print(f"[OK] Отпечаток лица сохранён для ученика ID: {student_id}")

    def update_last_seen(self, student_id):
        """
        Обновить время последнего появления ученика.

        Args:
            student_id: ID ученика.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'UPDATE students SET last_seen = ? WHERE id = ?',
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), student_id)
        )
        self.connection.commit()

    def get_all_encodings(self):
        """
        Получение всех отпечатков лиц из базы для распознавания.

        Returns:
            Кортеж (known_names, known_encodings, student_ids).
                - known_names: Список строк вида "Имя Фамилия".
                - known_encodings: Список numpy.ndarray (512 чисел каждый).
                - student_ids: Список int (ID учеников).
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'SELECT id, first_name, last_name, photo_path, face_encoding '
            'FROM students WHERE is_active = 1'
        )

        rows = cursor.fetchall()

        known_names = []
        known_encodings = []
        student_ids = []

        for row in rows:
            if row['face_encoding']:
                encoding = pickle.loads(row['face_encoding'])
                known_encodings.append(encoding)
                # Имя и фамилия вместо пути к файлу
                name = f"{row['first_name']} {row['last_name']}"
                known_names.append(name)
                student_ids.append(row['id'])

        return known_names, known_encodings, student_ids

    def deactivate_student(self, student_id):
        """
        Деактивация ученика (мягкое удаление).

        Args:
            student_id: ID ученика.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'UPDATE students SET is_active = 0 WHERE id = ?',
            (student_id,)
        )
        self.connection.commit()
        print(f"[OK] Ученик ID:{student_id} деактивирован")

    def count_students(self):
        """
        Подсчёт активных учеников в базе.

        Returns:
            Количество активных учеников (int).
        """
        cursor = self.connection.cursor()
        cursor.execute('SELECT COUNT(*) FROM students WHERE is_active = 1')
        return cursor.fetchone()[0]

    # =========================================================================
    # МЕТОДЫ ДЛЯ РАБОТЫ С НАРУШЕНИЯМИ
    # =========================================================================

    def log_incident(self, student_id, student_name, student_class,
                     camera_id, zone_type, zone_name, photo_evidence=None):
        """
        Запись нарушения в лог.

        Args:
            student_id: ID ученика.
            student_name: Полное имя.
            student_class: Класс.
            camera_id: ID камеры.
            zone_type: Тип зоны ('CRITICAL'/'MONITORING').
            zone_name: Название зоны.
            photo_evidence: Путь к фото нарушения (опционально).

        Returns:
            ID записи о нарушении (int).
        """
        cursor = self.connection.cursor()

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute('''
            INSERT INTO incidents_log
            (student_id, student_name, student_class, camera_id,
             zone_type, zone_name, timestamp, photo_evidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (student_id, student_name, student_class, camera_id,
              zone_type, zone_name, timestamp, photo_evidence))

        self.connection.commit()

        incident_id = cursor.lastrowid
        print(f"[WARN] Нарушение записано! ID: {incident_id} | {student_name} в {zone_name}")

        return incident_id

    def mark_alert_sent(self, incident_id):
        """
        Отметить, что уведомление отправлено в Telegram.

        Args:
            incident_id: ID нарушения.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'UPDATE incidents_log SET alert_sent = 1 WHERE id = ?',
            (incident_id,)
        )
        self.connection.commit()

    def resolve_incident(self, incident_id, resolved_by, notes=""):
        """
        Отметить нарушение как разобранное.

        Args:
            incident_id: ID нарушения.
            resolved_by: Кто разобрал (имя).
            notes: Заметки.
        """
        cursor = self.connection.cursor()
        cursor.execute('''
            UPDATE incidents_log
            SET resolved = 1, resolved_by = ?, resolved_at = ?, notes = ?
            WHERE id = ?
        ''', (resolved_by, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              notes, incident_id))

        self.connection.commit()
        print(f"[OK] Нарушение ID:{incident_id} разобрано")

    def get_recent_incidents(self, limit=10, unresolved_only=False):
        """
        Получение последних нарушений.

        Args:
            limit: Сколько записей вернуть (10 по умолчанию).
            unresolved_only: Только неразобранные.

        Returns:
            Список словарей с данными о нарушениях.
        """
        cursor = self.connection.cursor()

        if unresolved_only:
            cursor.execute('''
                SELECT * FROM incidents_log
                WHERE resolved = 0
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (limit,))
        else:
            cursor.execute('''
                SELECT * FROM incidents_log
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (limit,))

        return [dict(row) for row in cursor.fetchall()]

    def get_incidents_by_date(self, date_str):
        """
        Получение нарушений за определённую дату.

        Args:
            date_str: Дата в формате 'YYYY-MM-DD'.

        Returns:
            Список словарей с нарушениями.
        """
        cursor = self.connection.cursor()
        cursor.execute('''
            SELECT * FROM incidents_log
            WHERE DATE(timestamp) = ?
            ORDER BY timestamp DESC
        ''', (date_str,))

        return [dict(row) for row in cursor.fetchall()]

    def count_incidents_today(self):
        """
        Подсчёт нарушений за сегодня.

        Returns:
            Количество нарушений (int).
        """
        cursor = self.connection.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute(
            'SELECT COUNT(*) FROM incidents_log WHERE DATE(timestamp) = ?',
            (today,)
        )
        return cursor.fetchone()[0]

    def count_incidents_by_student(self, student_id):
        """
        Подсчёт нарушений конкретного ученика.

        Args:
            student_id: ID ученика.

        Returns:
            Количество нарушений (int).
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'SELECT COUNT(*) FROM incidents_log WHERE student_id = ?',
            (student_id,)
        )
        return cursor.fetchone()[0]

    # =========================================================================
    # МЕТОДЫ ДЛЯ ЛОГА ДОСТУПА
    # =========================================================================

    def log_access(self, student_id, student_name, camera_id, zone_type,
                   action="entry"):
        """
        Запись события в лог доступа.

        Args:
            student_id: ID ученика.
            student_name: Полное имя.
            camera_id: ID камеры.
            zone_type: Тип зоны.
            action: Действие ('entry' — вход, 'exit' — выход, 'detected' — обнаружен).

        Returns:
            ID записи (int).
        """
        cursor = self.connection.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute('''
            INSERT INTO access_log
            (student_id, student_name, camera_id, zone_type, timestamp, action)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (student_id, student_name, camera_id, zone_type, timestamp, action))

        self.connection.commit()
        return cursor.lastrowid

    def get_recent_access_log(self, limit=20):
        """
        Получение последних записей лога доступа.

        Args:
            limit: Сколько записей вернуть (20 по умолчанию).

        Returns:
            Список словарей.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            'SELECT * FROM access_log ORDER BY timestamp DESC LIMIT ?',
            (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def count_access_today(self):
        """
        Подсчёт событий доступа за сегодня.

        Returns:
            Количество событий (int).
        """
        cursor = self.connection.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute(
            'SELECT COUNT(*) FROM access_log WHERE DATE(timestamp) = ?',
            (today,)
        )
        return cursor.fetchone()[0]

    # =========================================================================
    # МЕТОДЫ ДЛЯ СТАТИСТИКИ
    # =========================================================================

    def get_statistics(self):
        """
        Получение общей статистики системы.

        Returns:
            Словарь со статистикой.
        """
        cursor = self.connection.cursor()
        stats = {}

        # Всего учеников
        cursor.execute('SELECT COUNT(*) FROM students WHERE is_active = 1')
        stats['total_students'] = cursor.fetchone()[0]

        # Нарушений сегодня
        stats['incidents_today'] = self.count_incidents_today()

        # Нарушений за неделю
        week_ago = datetime.now() - timedelta(days=7)
        cursor.execute(
            'SELECT COUNT(*) FROM incidents_log WHERE timestamp >= ?',
            (week_ago.strftime("%Y-%m-%d %H:%M:%S"),)
        )
        stats['incidents_week'] = cursor.fetchone()[0]

        # Всего нарушений
        cursor.execute('SELECT COUNT(*) FROM incidents_log')
        stats['incidents_total'] = cursor.fetchone()[0]

        # Неразобранных нарушений
        cursor.execute('SELECT COUNT(*) FROM incidents_log WHERE resolved = 0')
        stats['unresolved'] = cursor.fetchone()[0]

        # Событий доступа сегодня
        stats['access_today'] = self.count_access_today()

        return stats

    def print_statistics(self):
        """Вывод статистики в консоль."""
        stats = self.get_statistics()

        print("\n" + "=" * 50)
        print("SafeSchool - Статистика")
        print("=" * 50)
        print(f"  Учеников в базе:       {stats['total_students']}")
        print(f"  Нарушений сегодня:     {stats['incidents_today']}")
        print(f"  Нарушений за неделю:   {stats['incidents_week']}")
        print(f"  Нарушений всего:       {stats['incidents_total']}")
        print(f"  Неразобранных:         {stats['unresolved']}")
        print(f"  Событий доступа:       {stats['access_today']}")
        print("=" * 50 + "\n")


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test_database():
    """
    Тестирование работы базы данных.

    Запуск: python database.py
    """
    print("\n" + "=" * 50)
    print("SafeSchool - Тестирование базы данных")
    print("=" * 50 + "\n")

    # Создаём экземпляр базы данных
    db = Database()

    # Выводим статистику
    db.print_statistics()

    # Показываем количество учеников
    count = db.count_students()
    print(f"Сейчас в базе {count} учеников(ка)\n")

    # Если есть ученики — показываем их
    if count > 0:
        students = db.get_all_students()
        print("Список учеников:")
        for student in students[:5]:
            print(
                f"   - {student['first_name']} {student['last_name']} "
                f"({student['class_name']})"
            )

        if count > 5:
            print(f"   ... и ещё {count - 5} учеников")

    db.close()
    print("[OK] Тестирование завершено!\n")


if __name__ == "__main__":
    test_database()
