import cv2
import time

print("🔒 SafeSchool v0.2 - Модуль камеры")
print("=" * 50)

# Инициализация камеры
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Ошибка: Камера не найдена!")
    exit()

print("✅ Камера успешно инициализирована!")
print("📹 Разрешение:", 
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

print("\n🎥 Показываем видео с камеры...")
print("Нажми 'q' для выхода\n")

frame_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    frame_count += 1
    
    # Текст на видео
    timestamp = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"SafeSchool CAM-01 | {timestamp}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow('SafeSchool - Camera Test', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Статистика
duration = time.time() - start_time
fps = frame_count / duration

print("\n" + "=" * 50)
print(f"📊 Статистика сеанса:")
print(f"   • Обработано кадров: {frame_count}")
print(f"   • Время работы: {duration:.1f} сек")
print(f"   • FPS: {fps:.1f}")
print("=" * 50)

cap.release()
cv2.destroyAllWindows()
print("\n✅ Готово!")  