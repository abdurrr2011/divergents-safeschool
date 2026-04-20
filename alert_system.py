"""
SafeSchool - Alert System
===========================
Обрабатывает результаты ZoneChecker и формирует уведомления для охранника.

Автор: Абдурахман

Логика:
    ZoneChecker определяет: кто + через какой проход.
    AlertSystem формирует: полное уведомление + логирует в БД.
"""

import os
from datetime import datetime


class AlertSystem:
    """
    Принимает данные от ZoneChecker и готовит уведомление.

    Типы событий:
        STUDENT_RECOGNIZED — ученик прошёл через проход (лицо распознано)
        UNKNOWN_PERSON     — неизвестный прошёл через проход (лицо не распознано)
    """

    def __init__(self, database=None, school_name="SafeSchool"):
        """
        Args:
            database: Экземпляр Database (для логирования).
            school_name: Название школы для уведомлений.
        """
        self.database = database
        self.school_name = school_name
        self.alert_count = 0
        self.last_alert_time = None

        print(f"[OK] AlertSystem готов")

    # =========================================================================
    # ОБРАБОТКА СОБЫТИЙ
    # =========================================================================

    def process(self, zone_result, face_result=None, camera_id="main"):
        """
        Главная функция: обработать результат ZoneChecker.

        Args:
            zone_result: Словарь от ZoneChecker.check():
                {
                    "alert": bool,
                    "level": str,
                    "passage_id": str,
                    "passage_name": str,
                    "message": str,
                    "reason": str,
                    "photo": bool,
                }
            face_result: Словарь от FaceRecognizer.recognize() (опционально).
            camera_id: Идентификатор камеры.

        Returns:
            Словарь с готовым уведомлением:
                {
                    "send": bool,           # Отправлять ли уведомление
                    "type": str,            # "student" или "unknown"
                    "level": str,           # "INFO" или "WARNING"
                    "text": str,            # Текст уведомления
                    "passage_name": str,    # Через какой проход
                    "student_name": str,    # Имя ученика или None
                    "student_class": str,   # Класс ученика или None
                    "confidence": float,    # Уверенность распознавания
                    "photo_needed": bool,   # Нужно ли фото
                    "incident_id": int,     # ID записи в БД или None
                }
        """
        # Если нет алерта — пропускаем
        if not zone_result or not zone_result.get("alert"):
            return {"send": False}

        reason = zone_result.get("reason", "")
        passage_name = zone_result.get("passage_name", "Неизвестно")
        level = zone_result.get("level", "INFO")
        now = datetime.now().strftime("%H:%M:%S")

        self.alert_count += 1
        self.last_alert_time = datetime.now()

        # ===== УЧЕНИК РАСПОЗНАН =====
        if reason == "STUDENT_RECOGNIZED" and face_result:
            student_name = face_result.get("name", "Неизвестно")
            confidence = face_result.get("confidence", 0.0)

            # Ищем класс в БД
            student_class = self._get_student_class(student_name)

            # Формируем текст
            text = (
                f"[{self.school_name}]\n\n"
                f"Ученик: {student_name} ({student_class})\n"
                f"Проход: {passage_name}\n"
                f"Время: {now}\n"
                f"Уверенность: {confidence:.0%}"
            )

            # Логируем в БД
            incident_id = self._log_to_database(
                student_name=student_name,
                student_class=student_class,
                camera_id=camera_id,
                passage_name=passage_name,
                level=level,
            )

            return {
                "send": True,
                "type": "student",
                "level": "INFO",
                "text": text,
                "passage_name": passage_name,
                "student_name": student_name,
                "student_class": student_class,
                "confidence": confidence,
                "photo_needed": True,
                "incident_id": incident_id,
            }

        # ===== НЕИЗВЕСТНЫЙ =====
        elif reason == "UNKNOWN_PERSON":
            text = (
                f"[{self.school_name}]\n\n"
                f"ВНИМАНИЕ!\n\n"
                f"Кто-то прошёл через: {passage_name}\n"
                f"Лицо НЕ распознано!\n"
                f"Время: {now}\n\n"
                f"Охранник: проверить!"
            )

            incident_id = self._log_to_database(
                student_name="Неизвестный",
                student_class="?",
                camera_id=camera_id,
                passage_name=passage_name,
                level="WARNING",
            )

            return {
                "send": True,
                "type": "unknown",
                "level": "WARNING",
                "text": text,
                "passage_name": passage_name,
                "student_name": None,
                "student_class": None,
                "confidence": 0.0,
                "photo_needed": True,
                "incident_id": incident_id,
            }

        # ===== ПРОЧЕЕ (COOLDOWN и т.д.) =====
        return {"send": False}

    # =========================================================================
    # БАЗА ДАННЫХ
    # =========================================================================

    def _get_student_class(self, student_name):
        """
        Найти класс ученика по имени в БД.

        Returns:
            Строка с классом или "?".
        """
        if self.database is None:
            return "?"

        try:
            # Ищем по имени (first_name)
            students = self.database.get_all_students(active_only=True)
            for student in students:
                full_name = f"{student['first_name']} {student['last_name']}"
                if student_name in full_name or student_name == student["first_name"]:
                    return student.get("class_name", "?")
        except Exception as e:
            print(f"[ERROR] Поиск класса: {e}")

        return "?"

    def _log_to_database(self, student_name, student_class, camera_id,
                         passage_name, level):
        """
        Записать событие в базу данных.

        Returns:
            ID записи или None.
        """
        if self.database is None:
            return None

        try:
            incident_id = self.database.log_incident(
                student_id=None,
                student_name=student_name,
                student_class=student_class,
                camera_id=camera_id,
                zone_type=level,
                zone_name=passage_name,
            )

            # Обновляем last_seen если это ученик
            if student_name != "Неизвестный" and self.database:
                students = self.database.get_all_students(active_only=True)
                for student in students:
                    full_name = f"{student['first_name']} {student['last_name']}"
                    if student_name in full_name or student_name == student["first_name"]:
                        self.database.update_last_seen(student["id"])
                        break

            return incident_id

        except Exception as e:
            print(f"[ERROR] Запись в БД: {e}")
            return None

    # =========================================================================
    # СТАТИСТИКА
    # =========================================================================

    def get_info(self):
        """Информация об AlertSystem."""
        return {
            "total_alerts": self.alert_count,
            "last_alert": (
                self.last_alert_time.strftime("%H:%M:%S")
                if self.last_alert_time else None
            ),
        }


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test():
    """
    Тестирование AlertSystem (без камеры и БД).

    Запуск: python alert_system.py
    """
    print("\n" + "=" * 60)
    print("SafeSchool - Alert System Test")
    print("=" * 60 + "\n")

    alert_sys = AlertSystem(school_name="Divergents Leadership School")

    # Сценарий 1: Ученик распознан
    print("Сценарий 1: Ученик распознан")
    zone_result = {
        "alert": True,
        "level": "INFO",
        "passage_id": "passage_1",
        "passage_name": "Главный проход",
        "reason": "STUDENT_RECOGNIZED",
        "photo": True,
    }
    face_result = {
        "name": "Ахмет",
        "confidence": 0.92,
        "is_known": True,
    }
    notification = alert_sys.process(zone_result, face_result)
    _print_notification(notification)

    # Сценарий 2: Неизвестный
    print("Сценарий 2: Неизвестный человек")
    zone_result = {
        "alert": True,
        "level": "WARNING",
        "passage_id": "passage_2",
        "passage_name": "Второй проход",
        "reason": "UNKNOWN_PERSON",
        "photo": True,
    }
    notification = alert_sys.process(zone_result)
    _print_notification(notification)

    # Сценарий 3: Нет алерта (кулдаун)
    print("Сценарий 3: Кулдаун (нет алерта)")
    zone_result = {"alert": False, "reason": "COOLDOWN"}
    notification = alert_sys.process(zone_result)
    _print_notification(notification)

    print("=" * 60)
    info = alert_sys.get_info()
    print(f"Всего алертов: {info['total_alerts']}")
    print("[OK] Тест завершён!\n")


def _print_notification(notification):
    if notification.get("send"):
        print(f"   ТИП: {notification['type'].upper()}")
        print(f"   УРОВЕНЬ: {notification['level']}")
        print(f"   ПРОХОД: {notification['passage_name']}")
        print(f"   ТЕКСТ:\n{notification['text']}\n")
    else:
        print("   Пропущено (нет алерта)\n")


if __name__ == "__main__":
    test()
