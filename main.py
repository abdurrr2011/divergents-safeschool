"""
SafeSchool — main.py
=====================
v1: Камера -> YOLO (люди) -> InsightFace (лица) -> Экран

Что делает:
  - YOLO рисует рамку [Person] на каждом человеке
  - InsightFace распознаёт лицо если видит его
  - Если распознал — показывает имя (зелёный)
  - Если не распознал — показывает Unknown (красный)

Author: Abdurakhman
School: Divergents Leadership School
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
from ultralytics import YOLO

from config import CAMERA, YOLO as YOLO_CFG, FACE, DATABASE, UI, SCHOOL, ensure_directories
from camera_manager import CameraManager
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from database import Database


def main():
    print("\n" + "=" * 50)
    print(f"SafeSchool v{SCHOOL['version']}")
    print(f"{SCHOOL['name']}")
    print("=" * 50 + "\n")

    ensure_directories()

    # ── 1. База данных ─────────────────────────────────
    print("[1/4] База данных...")
    db = Database(db_path=DATABASE["path"])

    # ── 2. Камера ──────────────────────────────────────
    print("\n[2/4] Камера...")
    camera = CameraManager(
        source=CAMERA["source"],
        width=CAMERA["width"],
        height=CAMERA["height"],
        mirror=CAMERA["mirror"],
    )

    # ── 3. YOLO — поиск людей ──────────────────────────
    print("\n[3/4] YOLO...")
    yolo = YOLO(YOLO_CFG["model"])
    yolo_conf = YOLO_CFG["confidence"]
    yolo_classes = YOLO_CFG["classes"]
    print("[OK] YOLO загружен")

    # ── 4. InsightFace — распознавание лиц ─────────────
    print("\n[4/4] InsightFace...")
    detector = FaceDetector(
        model_name=FACE["model"],
        tolerance=FACE["tolerance"],
    )
    recognizer = FaceRecognizer(
        photos_dir=FACE["photos_dir"],
        threshold=FACE["tolerance"],
        encoding_file=FACE["encodings_file"],
    )
    recognizer.set_app(detector.app)
    recognizer.load()

    # ── Запуск ─────────────────────────────────────────
    print("\n" + "=" * 50)
    print("[OK] Всё загружено!")
    print("=" * 50 + "\n")

    if not camera.start():
        print("[ERROR] Камера не запустилась!")
        return

    window = UI["window_name"]
    colors = UI["colors"]
    school_name = SCHOOL["name"]

    print(f"Окно: '{window}'")
    print("Q = выход, S = скриншот\n")

    frame_skip = 0
    no_person_count = 0     # сколько кадров подряд нет людей
    no_face_count = 0       # сколько кадров подряд нет лиц
    MAX_EMPTY = 3           # после этого очищаем last_*

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            frame_skip += 1
            display = frame.copy()

            # ── Шаг 1: YOLO — найти людей ──────────────
            persons = []
            if frame_skip % 3 == 0:
                try:
                    results = yolo(frame, conf=yolo_conf, classes=yolo_classes, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            persons.append({"bbox": [x1, y1, x2, y2]})
                    if persons:
                        no_person_count = 0
                    else:
                        no_person_count += 1
                except Exception as e:
                    print(f"[ERROR] YOLO: {e}")
                    no_person_count += 1

            # если людей нет уже несколько кадров — не показываем старые рамки
            if no_person_count >= MAX_EMPTY:
                persons = []
            elif not persons and no_person_count < MAX_EMPTY:
                # ещё не прошло достаточно кадров — пока не рисуем людей
                # (ждём результат следующего кадра YOLO)
                pass

            # ── Шаг 2: InsightFace — найти лица ────────
            faces_raw = []
            if frame_skip % 2 == 0:
                try:
                    faces_raw = detector.detect(frame)
                    if faces_raw:
                        no_face_count = 0
                    else:
                        no_face_count += 1
                except Exception:
                    no_face_count += 1

            # если лиц нет уже несколько кадров — очищаем
            if no_face_count >= MAX_EMPTY:
                faces_raw = []

            # распознаём каждое лицо
            face_results = []
            for face in faces_raw:
                if not hasattr(face, 'bbox') or not hasattr(face, 'embedding'):
                    continue
                rec = None
                try:
                    rec = recognizer.recognize(face.embedding)
                except Exception:
                    pass
                face_results.append({
                    "bbox": face.bbox.tolist(),
                    "recognition": rec,
                })

            # ── Шаг 3: Рисуем на кадре ──────────────────
            for person in persons:
                px1, py1, px2, py2 = [int(v) for v in person["bbox"]]

                label = "Person"
                color = colors["person_box"]  # жёлтая

                for fr in face_results:
                    fb = fr["bbox"]
                    fcx = (fb[0] + fb[2]) / 2
                    fcy = (fb[1] + fb[3]) / 2

                    if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                        rec = fr["recognition"]
                        if rec and rec["is_known"]:
                            label = f"{rec['name']} ({rec['confidence']:.0%})"
                            color = colors["known"]  # зелёная
                        else:
                            label = "Unknown"
                            color = colors["unknown"]  # красная
                        break

                cv2.rectangle(display, (px1, py1), (px2, py2), color, 2)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = py1 - 10 if py1 > 30 else py2 + 25
                cv2.rectangle(display, (px1, ty - th - 5), (px1 + tw + 10, ty + 5), color, -1)
                cv2.putText(display, label, (px1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # рамки лиц (поменьше)
            for fr in face_results:
                x1, y1, x2, y2 = [int(v) for v in fr["bbox"]]
                rec = fr["recognition"]
                if rec and rec["is_known"]:
                    fc = colors["known"]
                    fl = f"{rec['name']} ({rec['confidence']:.0%})"
                else:
                    fc = colors["unknown"]
                    fl = "Unknown"

                cv2.rectangle(display, (x1, y1), (x2, y2), fc, 1)

                (tw, th), _ = cv2.getTextSize(fl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                fy = y2 + 18 if y2 + 18 < display.shape[0] - 5 else y1 - 8
                cv2.rectangle(display, (x1, fy - th - 3), (x1 + tw + 6, fy + 3), fc, -1)
                cv2.putText(display, fl, (x1 + 3, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # ── Шаг 4: Верхняя панель ───────────────────
            h, w = display.shape[:2]
            cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)
            cv2.putText(display, f"FPS: {camera.fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display, f"Persons: {len(persons)}", (170, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
            cv2.putText(display, f"Faces: {len(face_results)}", (370, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display, school_name, (w - 350, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # ── Показать ────────────────────────────────
            cv2.imshow(window, display)

            # клавиши
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join("screenshots", f"{timestamp}.jpg")
                os.makedirs("screenshots", exist_ok=True)
                cv2.imwrite(path, display)
                print(f"[OK] Скриншот: {path}")

    except KeyboardInterrupt:
        print("\n[INFO] Остановлено")

    finally:
        camera.stop()
        cv2.destroyAllWindows()
        db.close()
        print("[OK] SafeSchool stopped\n")


if __name__ == "__main__":
    main()
