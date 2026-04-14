# Все настройки в одном месте:

# Камера
CAMERA_INDEX = 0              # Какую камеру использовать
CAMERA_WIDTH = 1280           # Ширина видео
CAMERA_HEIGHT = 720            # Высота

# AI настройки
FACE_CONFIDENCE = 0.6          # Точность детекции (0-1)
RECOGNITION_THRESHOLD = 0.8    # Порог распознавания

# База данных
DB_NAME = "safeschool.db"      # Имя файла БД

# Зоны (где можно/нельзя)
ZONES = {
    "main_entrance": {
        "name": "Главный вход",
        "type": "CRITICAL",     # Критическая!
        "allowed": [],          # Никому нельзя!
    },
    "corridor": {
        "name": "Коридор",
        "type": "NORMAL",       # Обычная зона
        "allowed": ["all"],     # Всем можно
    }
}

# Telegram
TELEGRAM_TOKEN = ""            # Токен бота (пустой пока)
TELEGRAM_CHAT_ID = ""          # ID охранника

# И т.д...