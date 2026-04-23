"""
SafeSchool - Main Module
==========================
Camera -> Face Detection -> Recognition -> Zone Check -> Notification

Author: Abdurakhman
School: Divergents Leadership School
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from config import (
    CAMERAS, DATABASE, TELEGRAM, FACE_RECOGNITION,
    SYSTEM, UI_CONFIG, LOGGING_CONFIG, PASSAGES, COOLDOWNS,
    ensure_directories, get_database_path,
)
from camera_manager import CameraManager
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from zone_checker import ZoneChecker
from alert_system import AlertSystem
from notification import NotificationManager
from database import Database


class SafeSchoolApp:

    def __init__(self):
        print("\n" + "=" * 60)
        print(f"SafeSchool v{SYSTEM['version']}")
        print(f"{SYSTEM['school_name']}, {SYSTEM['city']}")
        print("=" * 60 + "\n")

        ensure_directories()

        print("[1/7] Database...")
        self.database = Database(db_path=get_database_path())

        print("\n[2/7] Camera...")
        camera_cfg = CAMERAS.get("webcam", {})
        self.camera = CameraManager(
            source=camera_cfg.get("source", 0),
            width=camera_cfg.get("width", 1280),
            height=camera_cfg.get("height", 720),
            mirror=camera_cfg.get("mirror", True),
        )

        print("\n[3/7] Face Detection...")
        self.detector = FaceDetector(
            model_name=FACE_RECOGNITION.get("model_name", "buffalo_l"),
            cpu=True,
            tolerance=FACE_RECOGNITION.get("tolerance", 0.55),
        )

        print("\n[4/7] Face Recognition...")
        self.recognizer = FaceRecognizer(
            photos_dir=FACE_RECOGNITION.get("photos_dir", "data/students_photos/"),
            threshold=FACE_RECOGNITION.get("tolerance", 0.55),
            encoding_file=FACE_RECOGNITION.get("encodings_file", "data/face_encodings.pkl"),
        )
        self.recognizer.set_app(self.detector.app)  # Share model — save 400MB RAM
        self.recognizer.load_training_data()

        print("\n[5/7] Zone Checker...")
        self.zone_checker = ZoneChecker(
            passages_config=PASSAGES,
            cooldowns_config=COOLDOWNS,
        )

        print("\n[6/7] Alert System...")
        self.alert_system = AlertSystem(
            database=self.database,
            school_name=SYSTEM.get("school_name", "SafeSchool"),
        )

        print("\n[7/7] Notifications...")
        self.notifier = NotificationManager(
            bot_token=TELEGRAM.get("bot_token", ""),
            chat_id=TELEGRAM.get("chat_id", ""),
            enabled=TELEGRAM.get("enabled", False),
        )

        self.ui_config = UI_CONFIG
        self.colors = UI_CONFIG.get("colors", {})

        self.session_start = time.time()
        self.detections_count = 0
        self.notifications_count = 0

        print("\n" + "=" * 60)
        print("[OK] All modules loaded!")
        print("=" * 60 + "\n")

    def run(self):
        if not self.camera.start():
            print("[ERROR] Camera failed to start!")
            return

        window_name = UI_CONFIG.get("window_name", "SafeSchool v1.0")
        print(f"[OK] Camera started! Window: '{window_name}'")
        print("     Press Q = quit, S = screenshot, I = stats\n")

        frame_skip = 0
        last_faces = []  # Remember last faces to avoid flicker

        try:
            while True:
                frame = self.camera.get_frame()
                if frame is None:
                    continue

                frame_skip += 1
                display = frame.copy()

                # Detect faces every 2nd frame
                faces = []
                try:
                    if frame_skip % 2 == 0:
                        faces = self.detector.detect(frame)
                        if faces:
                            last_faces = faces  # Save for next frame
                except Exception:
                    faces = []

                # Use last known faces if no new detection
                if not faces and last_faces:
                    faces = last_faces

                # Process found faces — draw on DISPLAY
                if faces:
                    try:
                        self._process_faces(faces, display)
                    except Exception:
                        pass

                    self.detections_count += 1
                else:
                    # No faces — check motion for unknown persons
                    try:
                        zone_result = self.zone_checker.check(frame=frame)
                        if zone_result.get("alert"):
                            alert_data = self.alert_system.process(zone_result)
                            if alert_data.get("send"):
                                self.notifier.send_alert(alert_data)
                                self.notifications_count += 1
                    except Exception:
                        pass  # ignore motion errors, keep camera running

                # Draw UI panel
                display = self._draw_ui(display, len(faces))

                # Show
                cv2.imshow(window_name, display)

                # Keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    self.camera.take_screenshot()
                elif key == ord("i"):
                    self._print_statistics()

        except KeyboardInterrupt:
            print("\n[INFO] Stopped by user")

        finally:
            self._shutdown()

    def _process_faces(self, faces, display):
        """Process faces and draw boxes + names on display frame."""
        for face in faces:
            try:
                if not hasattr(face, 'bbox'):
                    continue
                face_bbox = face.bbox.tolist()

                embedding = getattr(face, 'embedding', None)
                if embedding is None:
                    continue

                # Recognize
                recognition = self.recognizer.recognize(embedding)

                # Draw box + name
                self._draw_face_result(display, face, recognition)

                # Determine passage
                zone_result = self.zone_checker.check(
                    frame=display,
                    face_result=recognition,
                    face_bbox=face_bbox,
                )

                if not zone_result.get("alert"):
                    continue

                # Form alert
                alert_data = self.alert_system.process(
                    zone_result=zone_result,
                    face_result=recognition,
                )

                # Send notification
                if alert_data.get("send"):
                    self.notifier.send_alert(alert_data)
                    self.notifications_count += 1

            except Exception as e:
                print(f"\n[ERROR] Face: {e}")

    def _draw_face_result(self, display, face, recognition):
        """Draw bounding box and name label on frame."""
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        if recognition and recognition.get("is_known"):
            color = (0, 255, 0)  # Green = known
            name = recognition.get("name", "Unknown")
            conf = recognition.get("confidence", 0)
            label = f"{name} ({conf:.0%})"
        else:
            color = (0, 0, 255)  # Red = unknown
            label = "Unknown"

        # Draw box
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        text_y = y1 - 10 if y1 > 30 else y2 + 25

        cv2.rectangle(display,
                      (x1, text_y - text_h - 5),
                      (x1 + text_w + 10, text_y + 5),
                      color, -1)

        # Draw label text
        cv2.putText(display, label, (x1 + 5, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def _draw_ui(self, display, face_count):
        """Draw top info panel."""
        h, w = display.shape[:2]
        cv2.rectangle(display, (0, 0), (w, 45), (0, 0, 0), -1)

        fps = self.camera.fps
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display, f"Faces: {face_count}", (170, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display, f"Alerts: {self.notifications_count}", (350, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        school = SYSTEM.get("school_name", "")
        cv2.putText(display, school, (w - 350, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return display

    def _print_statistics(self):
        elapsed = time.time() - self.session_start
        minutes = elapsed / 60

        print("\n" + "=" * 40)
        print("SafeSchool - Session Stats")
        print("=" * 40)
        print(f"  Uptime:        {minutes:.1f} min")
        print(f"  FPS:           {self.camera.fps:.1f}")
        print(f"  Frames:        {self.camera.frame_count}")
        print(f"  Detections:    {self.detections_count}")
        print(f"  Notifications: {self.notifications_count}")
        print(f"  Students DB:   {len(self.recognizer.known_names)}")
        print("=" * 40 + "\n")

        if self.database:
            self.database.print_statistics()

    def _shutdown(self):
        print("\n[INFO] Shutting down...")
        self.camera.stop()
        cv2.destroyAllWindows()
        self._print_statistics()
        if self.database:
            self.database.close()
        print("[OK] SafeSchool stopped\n")


def main():
    app = SafeSchoolApp()
    app.run()


if __name__ == "__main__":
    main()
