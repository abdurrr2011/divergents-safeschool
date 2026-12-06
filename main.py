"""
SafeSchool — main.py
=====================
v1: Камера -> YOLO (люди) -> InsightFace (лица) -> Экран

Поддержка:
  - Одна камера (веб-камера) для тестов
  - Несколько камер через NVR (автоматический поиск)

Author: Abdurakhman
School: Divergents Leadership School
"""

import sys
import os
import time
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from ultralytics import YOLO

from config import CAMERA, YOLO as YOLO_CFG, FACE, DATABASE, UI, SCHOOL, NVR, ensure_directories, load_nvr_devices
from camera_manager import CameraManager, MultiCameraManager
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from database import Database


# ═══════════════════════════════════════════════════════════
#  Режим 1: Одна камера (веб-камера для тестов)
# ═══════════════════════════════════════════════════════════

def run_single_camera():
    """Одна камера — как раньше, для тестов на веб-камере."""
    print("\n[MODE] Одна камера (тест)")

    ensure_directories()

    # ── 1. База данных ──
    print("[1/4] База данных...")
    db = Database(db_path=DATABASE["path"])

    # ── 2. Камера ──
    print("\n[2/4] Камера...")
    camera = CameraManager(
        source=CAMERA["source"],
        width=CAMERA["width"],
        height=CAMERA["height"],
        mirror=CAMERA["mirror"],
    )

    # ── 3. YOLO ──
    print("\n[3/4] YOLO...")
    yolo = YOLO(YOLO_CFG["model"])
    yolo_conf = YOLO_CFG["confidence"]
    yolo_classes = YOLO_CFG["classes"]
    print("[OK] YOLO загружен")

    # ── 4. InsightFace ──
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

    # ── Запуск ──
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
    print("Q = выход, S = скриншот, M = мульти-режим\n")

    frame_skip = 0
    cached_persons = []
    cached_face_results = []
    empty_person_frames = 0
    empty_face_frames = 0
    CLEAR_AFTER = 5

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            frame_skip += 1
            display = frame.copy()

            # ── YOLO — каждый 2-й кадр ──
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

            if empty_person_frames >= CLEAR_AFTER:
                cached_persons = []

            persons = cached_persons

            # ── InsightFace — каждый 2-й кадр ──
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

            if empty_face_frames >= CLEAR_AFTER:
                cached_face_results = []

            face_results = cached_face_results

            # ── Рисуем рамки ──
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
                            label = rec['name']
                            color = (0, 255, 0)
                        else:
                            label = "Person"
                            color = (0, 0, 255)
                        break

                cv2.rectangle(display, (px1, py1), (px2, py2), color, 2)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = py1 - 10 if py1 > 30 else py2 + 25
                cv2.rectangle(display, (px1, ty - th - 5), (px1 + tw + 10, ty + 5), color, -1)
                cv2.putText(display, label, (px1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # ── Верхняя панель ──
            h, w = display.shape[:2]
            cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)
            cv2.putText(display, f"FPS: {camera.fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display, f"Persons: {len(persons)}", (170, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
            cv2.putText(display, f"Faces: {len(face_results)}", (370, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display, school_name, (w - 350, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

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


# ═══════════════════════════════════════════════════════════
#  Режим 2: Несколько камер через NVR
# ═══════════════════════════════════════════════════════════

def _process_camera_frame(frame, cache, yolo, yolo_conf, yolo_classes,
                          detector, recognizer, frame_skip, CELL_W, CELL_H):
    """Обработать один кадр камеры: YOLO + InsightFace + рамки.
    Возвращает маленький кадр (CELL_W x CELL_H) с рамками и полоской.
    """
    # уменьшаем кадр
    small = cv2.resize(frame, (CELL_W, CELL_H - 30))
    fh, fw = frame.shape[:2]

    # ── YOLO — каждый 3-й кадр ──
    if frame_skip % 3 == 0:
        try:
            new_persons = []
            results = yolo(frame, conf=yolo_conf, classes=yolo_classes, verbose=False)
            for r in results:
                for box in r.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    sx1 = int(bx1 * CELL_W / fw)
                    sy1 = int(by1 * (CELL_H - 30) / fh)
                    sx2 = int(bx2 * CELL_W / fw)
                    sy2 = int(by2 * (CELL_H - 30) / fh)
                    new_persons.append({"bbox": [sx1, sy1, sx2, sy2]})

            if new_persons:
                cache["persons"] = new_persons
                cache["empty_person"] = 0
            else:
                cache["empty_person"] += 1
        except Exception:
            cache["empty_person"] += 1

    if cache["empty_person"] >= 5:
        cache["persons"] = []

    # ── InsightFace — каждый 5-й кадр ──
    if frame_skip % 5 == 0:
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
                    fb = face.bbox.tolist()
                    sfb = [
                        int(fb[0] * CELL_W / fw),
                        int(fb[1] * (CELL_H - 30) / fh),
                        int(fb[2] * CELL_W / fw),
                        int(fb[3] * (CELL_H - 30) / fh),
                    ]
                    new_face_results.append({
                        "bbox": sfb,
                        "recognition": rec,
                    })
                cache["faces"] = new_face_results
                cache["empty_face"] = 0
            else:
                cache["empty_face"] += 1
        except Exception:
            cache["empty_face"] += 1

    if cache["empty_face"] >= 5:
        cache["faces"] = []

    # ── Рисуем рамки ──
    colors = UI["colors"]
    for person in cache["persons"]:
        px1, py1, px2, py2 = [int(v) for v in person["bbox"]]

        label = "Person"
        color = colors["person_box"]

        for fr in cache["faces"]:
            fb = fr["bbox"]
            fcx = (fb[0] + fb[2]) / 2
            fcy = (fb[1] + fb[3]) / 2

            if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                rec = fr["recognition"]
                if rec and rec["is_known"]:
                    label = rec['name']
                    color = (0, 255, 0)
                else:
                    label = "Person"
                    color = (0, 0, 255)
                break

        cv2.rectangle(small, (px1, py1), (px2, py2), color, 1)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        ty = py1 - 5 if py1 > 20 else py2 + 15
        cv2.rectangle(small, (px1, ty - th - 3), (px1 + tw + 6, ty + 3), color, -1)
        cv2.putText(small, label, (px1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return small


def run_multi_camera():
    """Несколько камер — два окна на двух мониторах."""
    print("\n[MODE] Мульти-камера (NVR, 2 монитора)")

    try:
        devices = load_nvr_devices()
    except (OSError, ValueError):
        print("[ERROR] Не удалось прочитать локальную конфигурацию NVR.")
        return
    if not devices:
        print("[ERROR] Укажи локальный файл в SAFESCHOOL_NVR_CONFIG.")
        return

    ensure_directories()

    # ── 1. База данных ──
    print("[1/5] База данных...")
    db = Database(db_path=DATABASE["path"])

    # ── 2. YOLO ──
    print("\n[2/5] YOLO...")
    yolo = YOLO(YOLO_CFG["model"])
    yolo_conf = YOLO_CFG["confidence"]
    yolo_classes = YOLO_CFG["classes"]
    print("[OK] YOLO загружен")

    # ── 3. InsightFace ──
    print("\n[3/5] InsightFace...")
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

    # ── 4. NVR — поиск камер ──
    print("\n[4/5] Поиск камер на NVR...")
    multi = MultiCameraManager({**NVR, "devices": devices})

    cameras = multi.discover_cameras()

    if not cameras:
        print("\n[ERROR] Камеры не найдены на NVR!")
        print("Проверь:")
        print("  1. Адрес NVR в локальной конфигурации")
        print("  2. Логин и пароль")
        print("  3. Подключение к разрешённой сети NVR")
        return

    print(f"\n[OK] Найдено камер: {len(cameras)}")

    # ── 5. Запуск ──
    print("\n[5/5] Запуск камер...")
    if not multi.start(cameras):
        print("[ERROR] Не удалось запустить камеры!")
        return

    # делим камеры на две группы
    enabled_cams = [i for i, c in enumerate(multi.cameras) if c["enabled"]]
    n_cams = len(enabled_cams)
    half = math.ceil(n_cams / 2)

    group1 = enabled_cams[:half]   # первая половина камер
    group2 = enabled_cams[half:]   # вторая половина камер

    print(f"\n" + "=" * 50)
    print(f"[OK] SafeSchool запущен! Камер: {n_cams}")
    print(f"     Монитор 1: {len(group1)} камер")
    print(f"     Монитор 2: {len(group2)} камер")
    print("=" * 50 + "\n")

    school_name = SCHOOL["name"]

    # размер одной ячейки
    CELL_W = 640
    CELL_H = 360

    # сетка для каждого монитора
    def calc_grid(cam_list):
        n = len(cam_list)
        if n == 0:
            return 1, 1, CELL_W, CELL_H
        c = math.ceil(math.sqrt(n))
        r = math.ceil(n / c)
        return c, r, c * CELL_W, r * CELL_H

    cols1, rows1, GRID1_W, GRID1_H = calc_grid(group1)
    cols2, rows2, GRID2_W, GRID2_H = calc_grid(group2)

    print(f"Монитор 1: {cols1}x{rows1} ({GRID1_W}x{GRID1_H}) — {len(group1)} камер")
    print(f"Монитор 2: {cols2}x{rows2} ({GRID2_W}x{GRID2_H}) — {len(group2)} камер")
    print("Q = выход, S = скриншот\n")

    # кеш для каждой камеры
    cam_caches = {}
    for i in enabled_cams:
        cam_caches[i] = {
            "persons": [],
            "faces": [],
            "empty_person": 0,
            "empty_face": 0,
        }

    frame_skip = 0

    # создаём два окна — ПОЛНОЭКРАННЫЙ РЕЖИМ
    win1 = "SafeSchool — Монитор 1"
    win2 = "SafeSchool — Монитор 2"
    cv2.namedWindow(win1, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win2, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win1, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(win2, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            frame_skip += 1

            grid1 = np.zeros((GRID1_H + 30, GRID1_W, 3), dtype=np.uint8)
            grid2 = np.zeros((GRID2_H + 30, GRID2_W, 3), dtype=np.uint8)

            all_frames = multi.get_all_frames()

            for idx, (frame, cam_info) in enumerate(all_frames):
                if frame is None or cam_info is None:
                    continue

                cache = cam_caches.get(idx)
                if cache is None:
                    continue

                # определяем в какую группу
                if idx in group1:
                    local_idx = group1.index(idx)
                    cols = cols1
                    grid = grid1
                elif idx in group2:
                    local_idx = group2.index(idx)
                    cols = cols2
                    grid = grid2
                else:
                    continue

                # обрабатываем кадр
                small = _process_camera_frame(
                    frame, cache, yolo, yolo_conf, yolo_classes,
                    detector, recognizer, frame_skip, CELL_W, CELL_H
                )

                # позиция в сетке
                col = local_idx % cols
                row = local_idx // cols
                x0 = col * CELL_W
                y0 = row * CELL_H + 30  # +30 для верхней панели

                # нижняя полоска с названием камеры
                bar = np.zeros((30, CELL_W, 3), dtype=np.uint8)
                cam_label = f"{cam_info['name']} | FPS: {cam_info.get('fps', 0):.0f}"
                cv2.putText(bar, cam_label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                # вставляем в сетку
                if y0 + CELL_H <= grid.shape[0]:
                    grid[y0:y0 + CELL_H - 30, x0:x0 + CELL_W] = small
                    grid[y0 + CELL_H - 30:y0 + CELL_H, x0:x0 + CELL_W] = bar

            # ── Верхняя панель для каждого монитора ──
            cv2.rectangle(grid1, (0, 0), (GRID1_W, 30), (30, 30, 30), -1)
            cv2.putText(grid1, f"SafeSchool | Монитор 1 | Камер: {len(group1)} | {school_name}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.rectangle(grid2, (0, 0), (GRID2_W, 30), (30, 30, 30), -1)
            cv2.putText(grid2, f"SafeSchool | Монитор 2 | Камер: {len(group2)} | {school_name}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow(win1, grid1)
            cv2.imshow(win2, grid2)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                os.makedirs("screenshots", exist_ok=True)
                cv2.imwrite(os.path.join("screenshots", f"monitor1_{timestamp}.jpg"), grid1)
                cv2.imwrite(os.path.join("screenshots", f"monitor2_{timestamp}.jpg"), grid2)
                print(f"[OK] Скриншоты сохранены")

    except KeyboardInterrupt:
        print("\n[INFO] Остановлено")

    finally:
        multi.stop()
        cv2.destroyAllWindows()
        db.close()
        print("[OK] SafeSchool stopped\n")


# ═══════════════════════════════════════════════════════════
#  Главное меню
# ═══════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 50)
    print(f"SafeSchool v{SCHOOL['version']}")
    print(f"{SCHOOL['name']}")
    print("=" * 50)

    # если запущено с --nvr — сразу режим 2 без вопросов (для автозапуска)
    if "--nvr" in sys.argv:
        print("\n[AUTO] Автозапуск — NVR режим")
        run_multi_camera()
        return

    print("""
Выбери режим:

  1 — Одна камера (веб-камера, для тестов)
  2 — Несколько камер (NVR)
""")

    choice = input("Введите 1 или 2: ").strip()

    if choice == "1":
        run_single_camera()
    elif choice == "2":
        run_multi_camera()
    else:
        print("[ERROR] Неверный выбор. Введи 1 или 2.")


if __name__ == "__main__":
    main()
