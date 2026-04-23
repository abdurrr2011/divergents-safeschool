"""
SafeSchool - Zone Checker
===========================
One camera watches TWO passages.
Detects WHICH passage a person walked through.

Author: Abdurakhman

Logic:
    Frame is divided by a horizontal line into two zones:
        - ABOVE line = Passage 1 (Main Passage)
        - BELOW line = Passage 2 (Second Passage)

    When face/motion detected:
    1. Get Y-coordinate of face/motion
    2. Compare with dividing line
    3. If above = Passage 1, below = Passage 2
"""

import time
from datetime import datetime

import cv2
import numpy as np


class ZoneChecker:
    """
    Determines which passage a person walked through.

    One camera -> frame divided into 2 zones by Y-coordinate.
    """

    def __init__(self, passages_config=None, cooldowns_config=None):
        """
        Args:
            passages_config: Dict from config.PASSAGES.
            cooldowns_config: Dict from config.COOLDOWNS.
        """
        self.passage_1 = (passages_config or {}).get("passage_1", {})
        self.passage_2 = (passages_config or {}).get("passage_2", {})

        self.passage_1_name = self.passage_1.get("name", "Main Passage")
        self.passage_2_name = self.passage_2.get("name", "Second Passage")

        # Dividing line (% of frame height)
        self.line_y_percent = self.passage_1.get("line_y_percent", 50)

        # Cooldowns
        cooldowns = cooldowns_config or {}
        self.student_cooldown = cooldowns.get("student_seconds", 30)
        self.unknown_cooldown = cooldowns.get("unknown_seconds", 15)
        self.cooldowns = {}

        # Previous frame for motion detection
        self.prev_frame_gray = None

        print(f"[OK] ZoneChecker ready ({self.passage_1_name} + {self.passage_2_name})")

    # =========================================================================
    # PASSAGE DETECTION
    # =========================================================================

    def detect_passage(self, face_bbox=None, motion_center=None, frame_height=720):
        """
        Determine which passage person walked through.

        Priority: face_bbox (more accurate) > motion_center.

        Args:
            face_bbox: Face box [x1, y1, x2, y2] or None.
            motion_center: Motion center (x, y) or None.
            frame_height: Frame height in pixels.

        Returns:
            Dict with passage_id, passage_name, center_y, method.
        """
        center_y = None
        method = None

        # Priority: face (more accurate than motion)
        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox
            center_y = (y1 + y2) / 2
            method = "face"

        elif motion_center is not None:
            center_y = motion_center[1]
            method = "motion"

        if center_y is None:
            return {
                "passage_id": None,
                "passage_name": "Unknown",
                "center_y": None,
                "method": None,
            }

        # Dividing line in pixels
        line_y = frame_height * (self.line_y_percent / 100.0)

        # ABOVE line = Passage 1, BELOW = Passage 2
        if center_y < line_y:
            passage_id = "passage_1"
            passage_name = self.passage_1_name
        else:
            passage_id = "passage_2"
            passage_name = self.passage_2_name

        return {
            "passage_id": passage_id,
            "passage_name": passage_name,
            "center_y": center_y,
            "method": method,
        }

    # =========================================================================
    # MAIN CHECK FUNCTION
    # =========================================================================

    def check(self, frame=None, face_result=None, face_bbox=None,
              camera_id="main"):
        """
        Main check function.

        Args:
            frame: Camera frame (numpy.ndarray, BGR).
            face_result: Dict from FaceRecognizer.
            face_bbox: Face box [x1, y1, x2, y2] or None.
            camera_id: Camera ID.

        Returns:
            Dict with alert, level, passage_id, passage_name, message, reason.
        """
        now = datetime.now().strftime("%H:%M:%S")
        frame_height = frame.shape[0] if frame is not None else 720

        # ===== SCENARIO 1: KNOWN FACE (student) =====
        if face_result and face_result.get("is_known"):
            name = face_result["name"]

            cooldown_key = f"{name}"
            if self._is_on_cooldown(cooldown_key):
                return {"alert": False, "reason": "COOLDOWN"}

            passage = self.detect_passage(
                face_bbox=face_bbox,
                frame_height=frame_height,
            )

            self._set_cooldown(cooldown_key, self.student_cooldown)

            return {
                "alert": True,
                "level": "INFO",
                "passage_id": passage["passage_id"],
                "passage_name": passage["passage_name"],
                "photo": True,
                "message": (
                    f"Student: {name}\n"
                    f"Passage: {passage['passage_name']}\n"
                    f"Time: {now}"
                ),
                "reason": "STUDENT_RECOGNIZED",
            }

        # ===== SCENARIO 2: UNKNOWN or NO FACE — check motion =====
        if frame is not None:
            motion = self._detect_motion(frame)

            if motion["detected"]:
                if self._is_on_cooldown("unknown"):
                    return {"alert": False, "reason": "COOLDOWN"}

                passage = self.detect_passage(
                    motion_center=motion["center"],
                    frame_height=frame_height,
                )

                self._set_cooldown("unknown", self.unknown_cooldown)

                return {
                    "alert": True,
                    "level": "WARNING",
                    "passage_id": passage["passage_id"],
                    "passage_name": passage["passage_name"],
                    "photo": True,
                    "message": (
                        f"Someone passed!\n"
                        f"Face NOT recognized\n"
                        f"Passage: {passage['passage_name']}\n"
                        f"Motion: {motion['amount']:.0f}%\n"
                        f"Time: {now}\n"
                        f"Guard: check!"
                    ),
                    "reason": "UNKNOWN_PERSON",
                }

            return {"alert": False, "reason": "NO_MOTION"}

        return {"alert": False, "reason": "NO_DATA"}

    # =========================================================================
    # MOTION DETECTION
    # =========================================================================

    def _detect_motion(self, frame):
        """
        Motion detection via frame comparison.

        Returns:
            Dict with detected, amount (0-100), center (cx, cy).
        """
        result = {"detected": False, "amount": 0.0, "center": None}

        if frame is None:
            return result

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame_gray is None:
            self.prev_frame_gray = gray
            return result

        diff = cv2.absdiff(self.prev_frame_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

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

        return result

    # =========================================================================
    # COOLDOWNS
    # =========================================================================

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

    # =========================================================================
    # DRAWING
    # =========================================================================

    def draw_overlay(self, frame, result):
        """
        Draw passage zones and result on frame.

        Args:
            frame: Frame (numpy.ndarray).
            result: Dict from check().

        Returns:
            Frame with overlaid info.
        """
        display = frame.copy()
        h, w = display.shape[:2]

        # Dividing line
        line_y = int(h * (self.line_y_percent / 100.0))

        # Semi-transparent zones
        overlay = display.copy()

        # Passage 1 (top) — light green
        cv2.rectangle(overlay, (0, 0), (w, line_y), (0, 100, 0), -1)
        # Passage 2 (bottom) — light blue
        cv2.rectangle(overlay, (0, line_y), (w, h), (0, 0, 100), -1)

        cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)

        # Dividing line
        cv2.line(display, (0, line_y), (w, line_y), (255, 255, 0), 2)

        # Passage labels
        cv2.putText(display, self.passage_1_name, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, self.passage_2_name, (10, line_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        # Alert result
        if result.get("alert"):
            level = result.get("level", "INFO")
            passage = result.get("passage_name", "")

            if level == "WARNING":
                color = (0, 165, 255)
                text = f"[!] {passage}: {result.get('reason', '')}"
            else:
                color = (0, 255, 0)
                text = f"[OK] {passage}: {result.get('reason', '')}"

            # Text background
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(display, (10, h - th - 15), (10 + tw + 10, h - 5),
                         color, -1)
            cv2.putText(display, text, (15, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return display


if __name__ == "__main__":
    print("ZoneChecker OK")
