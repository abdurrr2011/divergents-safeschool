SafeSchool 🎓
Система умного видеонаблюдения с распознаванием лиц для школ.

🎯 ЧТО Я СДЕЛАЛ:
13.04.2026 — Окружение
✅ Git на Windows (школа) и Mac (дом)
✅ GitHub аккаунт abdurai
✅ Репозиторий safeschool
✅ Авторизация (токен)
✅ Создал структуру проекта (9 файлов)

Научился: Git, GitHub, Terminal, Personal Access Token

14.04.2026 — Фундамент (День 1)
✅ Переименовал файлы: camera_test → camera_manager, face_detection → face_detector
✅ Создал: face_recognizer, zone_checker, alert_system
✅ Написал config.py ⚙️ — настройки системы
✅ Написал database.py 🗄️ — база данных SQLite
✅ Загрузил всё на GitHub

Структура проекта:

safeschool/
├── config.py ⚙️ Настройки
├── database.py 🗄️ База данных
├── camera_manager.py 📹 Камера
├── face_detector.py 🔍 Детекция лиц
├── face_recognizer.py 🧠 Распознавание (пустой)
├── zone_checker.py 📍 Зоны (пустой)
├── alert_system.py ⚠️ Тревоги (пустой)
├── notification.py 📱 Telegram (пустой)
└── main.py 🚀 Главный файл (пустой)




---

### 15.04.2026 — Реальный код! (День 2) 

#### ✅ ГОТОВЫЕ ФАЙЛЫ:

**config.py** ⚙️  
✅ Камеры (веб-камера для MVP)  
✅ База данных (SQLite)  
✅ Telegram (заготовка)  
✅ Зоны (CRITICAL / MONITORING)  
✅ Отладка (use_webcam=True)

**database.py** 🗄️  
✅ Авто-создание таблиц (students, incidents_log, access_log)  
✅ Добавление учеников  
✅ Логирование нарушений  
✅ Статистика (сегодня, за неделю)

**camera_manager.py** 📹  
✅ Веб-камера работает!  
✅ IP-камеры RTSP (для потом)  
✅ Получение кадров RGB (для AI)  
✅ Окно превью  
✅ **ПРОТЕСТИРОВАНО НА MAC!** ✅ (вижу себя 1280x720)

#### ❌ ПУСТЫЕ ФАЙЛЫ (скоро буду писать):
- [ ] `face_detector.py` — следующий!
- [ ] `face_recognizer.py`
- [ ] `zone_checker.py`
- [ ] `alert_system.py`
- [ ] `notification.py`
- [ ] `main.py`

---

## 📊 СТАТИСТИКА:

⏰ Время работы: ~5-6 часов  
📝 Файлов создано: 9  
🆑 Навыков: Git, GitHub, SQLite, OpenCV, Camera API  
🚀 Готовность к MVP: **35%** (было 15%)

---

## 📅 ПЛАН:

**Завтра (16.04):**  
[ ] Написать face_detector.py (находит лица)  
[ ] Написать face_recognizer.py (узнаёт кто это)  
[ ] Протестировать: программа должна сказать "Привет, Абдурахман!"  
[ ] Commit + Push

---

## 💻 КАК ЗАПУСКАТЬ:

bash
# Проверить конфигурацию
python config.py

# Проверить базу данных
python database.py

# Тестировать камеру
python camera_manager.py

# Запустить систему (когда будет готово!)
python main.py


🔧 ТЕХНОЛОГИИ:
Python 3.10+ | OpenCV | face_recognition | SQLite | Telegram Bot API

Всё бесплатно ✓ | Русский + Казахский ✓

```
👤 Автор:
Абдурахман Сагынгалиев — ученик 8 класса, Интернат-школа, Усть-Каменогорск

GitHub: github.com/abdurai/safeschool
