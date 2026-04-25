"""
SafeSchool - Zone Checker
===========================
One camera watches TWO passages (side by side).
Detects WHICH passage a person walked through.

Author: Abdurakhman

Logic:
    Frame divided by vertical line (X-coordinate):
        LEFT of line  = Passage 1 (Main Passage)
        RIGHT of line = Passage 2 (Second Passage)
"""

import time
from datetime import datetime

import cv2
import numpy as np


class ZoneChecker:

    def __init__(self, passages_config=None, cooldowns_config=None):
        self.passage_1 = (passages_config or {}).get("passage_1", {})
        self.passage_2 = (passages_config or {}).get("passage_2", {})

        self.passage_1_name = self.passage_1.get("name", "Main Passage")
        self.passage_2_name = self.passage_2.get("name", "Second Passage")

        # Vertical line — LEFT = Passage 1, RIGHT = Passage 2
        self.line_x_percent = self.passage_1.get("line_x_percent", 50)

        cooldowns = cooldowns_config or {}
        self.student_cooldown = cooldowns.get("student_seconds", 300)
        self.unknown_cooldown = cooldowns.get("unknown_seconds", 120)
        self.cooldowns = {}

        self.prev_frame_gray = None

        print(f"[OK] ZoneChecker ready ({self.passage_1_name} + {self.passage_2_name})")
        print(f"     Split: vertical line at {self.line_x_percent}% of width")

    def detect_passage(self, face_bbox=None, motion_center=None, frame_width=1280):
        center_x = None
        method = None

        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox
            center_x = (x1 + x2) / 2
            method = "face"
        elif motion_center is not None:
            center_x = motion_center[0]
            method = "motion"

        if center_x is None:
            return {"passage_id": None, "passage_name": "Unknown", "center_x": None, "method": None}

        line_x = frame_width * (self.line_x_percent / 100.0)

        if center_x < line_x:
            return {"passage_id": "passage_1", "passage_name": self.passage_1_name, "center_x": center_x, "method": method}
        else:
            return {"passage_id": "passage_2", "passage_name": self.passage_2_name, "center_x": center_x, "method": method}

    def check(self, frame=None, face_result=None, face_bbox=None, camera_id="main"):
        now = datetime.now().strftime("%H:%M:%S")
        frame_width = frame.shape[1] if frame is not None else 1280

        # SCENARIO 1: Known face
        if face_result and face_result.get("is_known"):
            name = face_result["name"]
            cooldown_key = f"{name}"
            if self._is_on_cooldown(cooldown_key):
                return {"alert": False, "reason": "COOLDOWN"}

            passage = self.detect_passage(face_bbox=face_bbox, frame_width=frame_width)
            self._set_cooldown(cooldown_key, self.student_cooldown)

            return {
                "alert": True, "level": "INFO",
                "passage_id": passage["passage_id"], "passage_name": passage["passage_name"],
                "photo": True,
                "message": f"Student: {name}\nPassage: {passage['passage_name']}\nTime: {now}",
                "reason": "STUDENT_RECOGNIZED",
            }

        # SCENARIO 2: No face — check motion
        if frame is not None:
            motion = self._detect_motion(frame)

            if motion["detected"]:
                if self._is_on_cooldown("unknown"):
                    return {"alert": False, "reason": "COOLDOWN"}

                passage = self.detect_passage(motion_center=motion["center"], frame_width=frame_width)
                self._set_cooldown("unknown", self.unknown_cooldown)

                return {
                    "alert": True, "level": "WARNING",
                    "passage_id": passage["passage_id"], "passage_name": passage["passage_name"],
                    "photo": True,
                    "message": f"Someone passed!\nFace NOT recognized\nPassage: {passage['passage_name']}\nMotion: {motion['amount']:.0f}%\nTime: {now}\nGuard: check!",
                    "reason": "UNKNOWN_PERSON",
                }

            return {"alert": False, "reason": "NO_MOTION"}

        return {"alert": False, "reason": "NO_DATA"}

    def _detect_motion(self, frame):
        result = {"detected": False, "amount": 0.0, "center": None}

        if frame is None:
            return result

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if self.prev_frame_gray is None:
                self.prev_frame_gray = gray
                return result

            diff = cv2.absdiff(self.prev_frame_gray, gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            total_area = 0
            best_area = 0
            best_rect = None
            frame_area = frame.shape[0] * frame.shape[1]

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 800:
                    continue
                total_area += area
                if area > best_area:
                    best_area = area
                    best_rect = cv2.boundingRect(contour)

            self.prev_frame_gray = gray

            if total_area == 0 or best_rect is None:
                return result

            x, y, w, h = best_rect
            cx, cy = x + w // 2, y + h // 2

            result["detected"] = True
            result["amount"] = min(100.0, (total_area / frame_area) * 100)
            result["center"] = (cx, cy)

        except Exception:
            pass

        return result

    def _is_on_cooldown(self, key):
        if key not in self.cooldowns:
            return False
        elapsed = time.time() - self.cooldowns[key]
        limit = self.student_cooldown if key != "unknown" else self.unknown_cooldown
        return elapsed < limit

    def _set_cooldown(self, key, seconds):
        self.cooldowns[key] = time.time()

    def clear_all_cooldowns(self):
        self.cooldowns.clear()


if __name__ == "__main__":
    print("ZoneChecker OK")
