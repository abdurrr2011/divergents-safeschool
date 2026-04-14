# Определяет нарушение или нет:

class ZoneChecker:
    
    def __init__(zones_config):
        """Загрузить конфигурацию зон из config.py"""
        
    def check(zone_id, student):
        """
        Проверяет: может ли этот ученик быть в этой зоне?
        
        Возвращает:
        - {"status": "OK", "action": "none"}           → Всё норм
        - {"status": "VIOLATION", "action": "alert"}    → НАРУШЕНИЕ!
        - {"status": "WARNING", "action": "log_only"}   → Просто записать
        """
        
    def get_zone_type(zone_id):
        """CRITICAL / NORMAL / MONITORING"""