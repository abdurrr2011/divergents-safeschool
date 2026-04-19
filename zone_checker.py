"""
SafeSchool - Zone Checker (FINAL v5)
=====================================
4 сценария. Чётко и просто.

Автор: Абдурахман
Школа: Divergents Leadership School
"""

import time
from datetime import datetime


class ZoneChecker:
    
    def __init__(self):
        self.cooldowns = {}
        self.permissions_today = {}
        print("✅ ZoneChecker готов")
    
    # ===== РАЗРЕШЕНИЯ =====
    
    def add_permission(self, name, cls, teacher="Учитель"):
        """Учитель разрешил выход"""
        self.permissions_today[name] = {
            "class": cls,
            "teacher": teacher,
            "time": datetime.now().strftime("%H:%M")
        }
    
    def remove_permission(self, name):
        if name in self.permissions_today:
            del self.permissions_today[name]
    
    def get_pending(self):
        """Кто ещё не вышел (с разрешением)"""
        return [
            {"name": n, "class": i["class"], "teacher": i["teacher"]}
            for n, i in self.permissions_today.items()
        ]
    
    # ===== ГЛАВНАЯ ФУНКЦИЯ =====
    
    def check_exit(self,
                   student_name="Unknown",
                   student_class=None,
                   face_seen=False):
        """
        Проверка выхода. Возвращает решение для охранника.
        
        Args:
            student_name: Имя ("Unknown" если не распознал)
            student_class: Класс ("8Б")
            face_seen: True/False увидела ли камера лицо
        
        Returns:
            dict: {alert, level, message, ...}
        """
        now = datetime.now().strftime("%H:%M:%S")
        
        # ========================================
        # СЦЕНАРИЙ 1 И 2: Лицо ВИДНО
        # ========================================
        if face_seen:
            
            # Есть разрешение?
            if student_name in self.permissions_today:
                perm = self.permissions_today[student_name]
                self.remove_permission(student_name)
                
                return {
                    'alert': True,
                    'level': 'INFO',
                    'sound': False,
                    'photo': True,
                    'message': (
                        f"✅ {student_name} ({student_class})\n"
                        f"Вышел с территории\n"
                        f"✅ Отпросился у {perm['teacher']}\n"
                        f"🕐 {now}"
                    ),
                    'reason': 'OK_WITH_PERM'
                }
            
            else:
                # НЕТ разрешения → ТРЕВОГА!
                key = f"exit_{student_name}"
                if self._cooldown(key):
                    return {'alert': False, 'reason': 'COOLDOWN'}
                
                return {
                    'alert': True,
                    'level': 'CRITICAL',
                    'sound': True,
                    'photo': True,
                    'video': True,
                    'message': (
                        f"🚨 {student_name} ({student_class or '?'})\n"
                        f"Пытается выйти!\n"
                        f"❌ НЕ ОТПРОСИЛСЯ!\n"
                        f"🕐 {now}\n\n"
                        f"🔴 ОСТАНОВИТЬ!"
                    ),
                    'reason': 'NO_PERM'
                }
        
        # ========================================
        # СЦЕНАРИЙ 3 И 4: Лицо НЕ ВИДНО
        # ========================================
        else:
            
            pending = self.get_pending()
            
            if pending:
                # === СЦЕНАРИЙ 3: Есть разрешение → проверь! ===
                
                # Берём ПЕРВОГО ожидающего (обычно один)
                p = pending[0]
                
                return {
                    'alert': True,
                    'level': 'WARNING',
                    'sound': False,
                    'photo': True,
                    'video': True,
                    'message': (
                        f"⚠️ На выходе: лицо не видно!\n\n"
                        f"📋 Учитель разрешил:\n"
                        f"   👤 {p['name']} ({p['class']})\n\n"
                        f"🔍 Возможно это он!\n"
                        f"🕐 {now}\n\n"
                        f"⚠️ Охранник: проверить!"
                    ),
                    'reason': 'CHECK_SPECIFIC_STUDENT'
                }
            
            else:
                # === СЦЕНАРИЙ 4: Никто не ждёт → ТРЕВОГА! ===
                
                return {
                    'alert': True,
                    'level': 'CRITICAL',
                    'sound': True,
                    'photo': True,
                    'video': True,
                    'message': (
                        f"🚨 КТО-ТО ВЫШЕЛ с территории!\n\n"
                        f"⚠️ Лицо НЕ распознано!\n"
                        f"❌ Никто не ожидался!\n"
                        f"🕐 {now}\n\n"
                        f"🔴 ПРОВЕРИТЬ!"
                    ),
                    'reason': 'UNKNOWN_NO_PERM'
                }
    
    def _cooldown(self, key, seconds=300):
        now = time.time()
        if key in self.cooldowns:
            if now - self.cooldowns[key] < seconds:
                return True
        self.cooldowns[key] = now
        return False


# =============================================================================
# ТЕСТ
# =============================================================================

def test():
    print("\n" + "=" * 60)
    print("🗺️ SAFE SCHOOL - 4 сценария (ФИНАЛ)")
    print("=" * 60 + "\n")
    
    z = ZoneChecker()
    
    # Учитель даёт разрешения Ахмету и Дине
    z.add_permission("Ахмет", "8Б", "Гульнара")
    z.add_permission("Дина", "9А", "Серик")
    
    tests = [
        ("1️⃣ Лицо видно + НЕТ разрешения → 🚨 ТРЕВОГА", 
         z.check_exit("Мадина", "10А", face_seen=True)),
        
        ("2️⃣ Лицо видно + ЕСТЬ разрешение → ✅ OK", 
         z.check_exit("Ахмет", "8Б", face_seen=True)),
        
        ("3️⃣ Лицо НЕ видно + ЕСТЬ разрешение → ⚠️ ПРОВЕРЬ [ИМЯ]", 
         z.check_exit(face_seen=False)),
        
        ("4️⃣ Лицо НЕ видно + НЕТ разрешения → 🚨 КТО-ТО ВЫШЕЛ", 
         None),  # Сначала очистим разрешения
    ]
    
    # Сценарий 4: убираем все разрешения
    z.permissions_today.clear()
    tests[3] = ("4️⃣ Лицо НЕ видно + НЕТ разрешения → 🚨 КТО-ТО ВЫШЕЛ",
               z.check_exit(face_seen=False))
    
    for desc, r in tests:
        if r is None:
            continue
        print(f"{desc}:")
        if r.get('alert'):
            print(f"   ⚡ [{r['level']}]")
            print(f'   📩\n{r["message"]}\n')
        else:
            print(f"   ✓ Тихо ({r['reason']})\n")
    
    print("=" * 60)
    print("✅ Готово!\n")


if __name__ == "__main__":
    test()