"""
SafeSchool — main.py
=====================
v1: Камера -> YOLO (люди) -> InsightFace (лица) -> Экран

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

    # кеш — чтобы рамки не мигали
    cached_persons = []
    cached_face_results = []

    # счётчики — сколько кадров подряд пусто
    empty_person_frames = 0
    empty_face_frames = 0
    CLEAR_AFTER = 5  # после 5 пустых кадров — убрать рамки

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            frame_skip += 1
            display = frame.copy()

            # ── Шаг 1: YOLO — найти людей (каждый 2-й кадр) ──
            if frame_skip % 2 == 0:
                try:
                    new_persons = []
                    results = yolo(frame, conf=yolo_conf, classes=yolo_classes, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            new_persons.append({"bbox": [x1, y1, x2, y2]})

                    if new_persons:
                        cached_persons = new_persons
                        empty_person_frames = 0
                    else:
                        empty_person_frames += 1

                except Exception as e:
                    print(f"[ERROR] YOLO: {e}")
                    empty_person_frames += 1

            # если людей нет 5 кадров — убрать рамки
            if empty_person_frames >= CLEAR_AFTER:
                cached_persons = []

            persons = cached_persons

            # ── Шаг 2: InsightFace — найти лица (каждый 2-й кадр) ──
            if frame_skip % 2 == 0:
                try:
                    new_faces = detector.detect(frame)

                    if new_faces:
                        new_face_results = []
                        for face in new_faces:
                            if not hasattr(face, 'bbox') or not hasattr(face, 'embedding'):
                                continue
                            rec = None
                            try:
                                rec = recognizer.recognize(face.embedding)
                            except Exception:
                                pass
                            new_face_results.append({
                                "bbox": face.bbox.tolist(),
                                "recognition": rec,
                            })
                        cached_face_results = new_face_results
                        empty_face_frames = 0
                    else:
                        empty_face_frames += 1

                except Exception:
                    empty_face_frames += 1

            # если лиц нет 5 кадров — убрать рамки
            if empty_face_frames >= CLEAR_AFTER:
                cached_face_results = []

            face_results = cached_face_results

            # ── Шаг 3: Рисуем на кадре ──────────────────
            for person in persons:
                px1, py1, px2, py2 = [int(v) for v in person["bbox"]]

                label = "Person"
                color = colors["person_box"]

                for fr in face_results:
                    fb = fr["bbox"]
                    fcx = (fb[0] + fb[2]) / 2
                    fcy = (fb[1] + fb[3]) / 2

                    if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                        rec = fr["recognition"]
                        if rec and rec["is_known"]:
                            label = rec["name"]
                        break

                cv2.rectangle(display, (px1, py1), (px2, py2), (0, 255, 0), 2)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = py1 - 10 if py1 > 30 else py2 + 25
                cv2.rectangle(display, (px1, ty - th - 5), (px1 + tw + 10, ty + 5), (0, 255, 0), -1)
                cv2.putText(display, label, (px1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            for fr in face_results:
                x1, y1, x2, y2 = [int(v) for v in fr["bbox"]]
                rec = fr["recognition"]
                if rec and rec["is_known"]:
                    fl = rec["name"]
                else:
                    continue

                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 1)

                (tw, th), _ = cv2.getTextSize(fl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                fy = y2 + 18 if y2 + 18 < display.shape[0] - 5 else y1 - 8
                cv2.rectangle(display, (x1, fy - th - 3), (x1 + tw + 6, fy + 3), (0, 255, 0), -1)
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
