"""
SafeSchool - Notification Module
==================================
Отправка уведомлений охраннику в Telegram.

Автор: Абдурахман

Как работает:
    AlertSystem формирует уведомление ->
    NotificationManager отправляет в Telegram ->
    Охранник получает сообщение с фото (если нужно).
"""

import os
import time


class NotificationManager:
    """
    Отправка уведомлений через Telegram бот.
    """

    def __init__(self, bot_token="", chat_id="", enabled=False):
        """
        Args:
            bot_token: Токен бота от @BotFather.
            chat_id: Chat ID охранника (от @userinfobot).
            enabled: Включены ли уведомления.
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = enabled

        self.bot = None
        self.messages_sent = 0
        self.errors_count = 0

        if self.enabled and bot_token and chat_id:
            self._init_bot()
        else:
            print("[INFO] Telegram уведомления ОТКЛЮЧЕНЫ")
            print("       Для включения заполни bot_token и chat_id в config.py")

    def _init_bot(self):
        """Инициализировать Telegram бота."""
        try:
            import telebot
            self.bot = telebot.TeleBot(self.bot_token)
            # Проверяем подключение
            self.bot.get_me()
            print(f"[OK] Telegram бот подключён (chat_id: {self.chat_id})")
        except ImportError:
            print("[WARN] python-telegram-bot не установлен!")
            print("       Установи: pip install pyTelegramBotAPI")
            self.enabled = False
        except Exception as e:
            print(f"[ERROR] Ошибка подключения Telegram: {e}")
            self.enabled = False

    # =========================================================================
    # ОТПРАВКА СООБЩЕНИЙ
    # =========================================================================

    def send_alert(self, alert_data, photo_path=None):
        """
        Отправить уведомление охраннику.

        Args:
            alert_data: Словарь от AlertSystem.process():
                {
                    "send": bool,
                    "type": str,        # "student" или "unknown"
                    "level": str,       # "INFO" или "WARNING"
                    "text": str,        # Текст уведомления
                    "passage_name": str,
                    "student_name": str,
                    "photo_needed": bool,
                }
            photo_path: Путь к фото (опционально).

        Returns:
            True если отправлено успешно.
        """
        if not self.enabled or not alert_data.get("send"):
            # Даже если выключено — выводим в консоль
            if alert_data.get("send"):
                self._print_to_console(alert_data)
            return False

        text = alert_data.get("text", "")
        if not text:
            return False

        try:
            # Если есть фото — отправляем с фото
            if photo_path and os.path.exists(photo_path) and alert_data.get("photo_needed"):
                with open(photo_path, "rb") as photo:
                    self.bot.send_photo(
                        chat_id=self.chat_id,
                        photo=photo,
                        caption=text,
                    )
            else:
                self.bot.send_message(
                    chat_id=self.chat_id,
                    text=text,
                )

            self.messages_sent += 1
            print(f"[OK] Telegram уведомление отправлено")
            return True

        except Exception as e:
            self.errors_count += 1
            print(f"[ERROR] Ошибка отправки Telegram: {e}")
            return False

    def send_text(self, text):
        """
        Отправить простое текстовое сообщение.

        Args:
            text: Текст сообщения.

        Returns:
            True если отправлено.
        """
        if not self.enabled or not self.bot:
            self._print_simple(text)
            return False

        try:
            self.bot.send_message(chat_id=self.chat_id, text=text)
            self.messages_sent += 1
            return True
        except Exception as e:
            self.errors_count += 1
            print(f"[ERROR] Ошибка отправки: {e}")
            return False

    # =========================================================================
    # КОНСОЛЬ (когда Telegram выключен)
    # =========================================================================

    def _print_to_console(self, alert_data):
        """Вывести алерт в консоль (когда Telegram выключен)."""
        level = alert_data.get("level", "INFO")
        alert_type = alert_data.get("type", "unknown")

        if level == "WARNING":
            print(f"\n{'!' * 50}")
            print(f"  [ВНИМАНИЕ] {alert_data.get('text', '')}")
            print(f"{'!' * 50}\n")
        else:
            print(f"\n{'-' * 50}")
            print(f"  [УВЕДОМЛЕНИЕ] {alert_data.get('text', '')}")
            print(f"{'-' * 50}\n")

    def _print_simple(self, text):
        """Простой вывод в консоль."""
        print(f"[TELEGRAM OFF] {text}")

    # =========================================================================
    # СТАТИСТИКА
    # =========================================================================

    def get_info(self):
        """Информация об уведомлениях."""
        return {
            "enabled": self.enabled,
            "messages_sent": self.messages_sent,
            "errors": self.errors_count,
        }


# =============================================================================
# ТЕСТИРОВАНИЕ
# =============================================================================

def test():
    """
    Тестирование уведомлений.

    Запуск: python notification.py
    """
    print("\n" + "=" * 60)
    print("SafeSchool - Notification Test")
    print("=" * 60 + "\n")

    # Создаём с отключённым Telegram (только консоль)
    notifier = NotificationManager(
        bot_token="",
        chat_id="",
        enabled=False,
    )

    # Тест 1: Уведомление об ученике
    print("Тест 1: Ученик распознан")
    alert1 = {
        "send": True,
        "type": "student",
        "level": "INFO",
        "text": (
            "[Divergents Leadership School]\n\n"
            "Ученик: Ахмет (8Б)\n"
            "Проход: Главный проход\n"
            "Время: 14:30:00\n"
            "Уверенность: 92%"
        ),
        "passage_name": "Главный проход",
        "photo_needed": False,
    }
    notifier.send_alert(alert1)

    # Тест 2: Предупреждение
    print("\nТест 2: Неизвестный")
    alert2 = {
        "send": True,
        "type": "unknown",
        "level": "WARNING",
        "text": (
            "[Divergents Leadership School]\n\n"
            "ВНИМАНИЕ!\n\n"
            "Кто-то прошёл через: Второй проход\n"
            "Лицо НЕ распознано!\n"
            "Время: 14:35:00\n\n"
            "Охранник: проверить!"
        ),
        "passage_name": "Второй проход",
        "photo_needed": False,
    }
    notifier.send_alert(alert2)

    # Тест 3: Без алерта
    print("\nТест 3: Нет алерта (кулдаун)")
    alert3 = {"send": False}
    notifier.send_alert(alert3)

    # Статистика
    info = notifier.get_info()
    print(f"\nСтатистика: отправлено={info['messages_sent']}, ошибок={info['errors']}")
    print("[OK] Тест завершён!\n")


if __name__ == "__main__":
    test()
