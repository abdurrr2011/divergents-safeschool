"""
SafeSchool - Face Detector Module (InsightFace)
================================================
Face detection and recognition using InsightFace (ArcFace).

Model: buffalo_l (~200MB, downloads on first run)
Accuracy: ~99.5% on LFW
Speed: ~50ms per face (GPU) / ~200ms (CPU)
"""

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis


class FaceDetector:
    """
    Face detection and recognition class.

    Uses InsightFace (ArcFace) - modern neural network
    for extracting 512-dimensional embeddings and comparing faces.
    """

    def __init__(self, model_name="buffalo_l", cpu=True, tolerance=0.55):
        """
        Initialize InsightFace face detector.

        Args:
            model_name: Model name.
                - "buffalo_l" — large, accurate (recommended)
                - "buffalo_sc" — small, fast
            cpu: Use CPU (True for MacBook without GPU).
            tolerance: Similarity threshold for face comparison (0.3-0.7).
                Lower = stricter, higher = more lenient.
        """
        self.model_name = model_name
        self.tolerance = tolerance
        self.detection_count = 0

        print(f"[INFO] Loading InsightFace model: {model_name}...")

        # Create face analyzer
        self.app = FaceAnalysis(name=model_name)

        # Load weights (~200MB on first run)
        if cpu:
            self.app.prepare(ctx_id=-1, det_size=(640, 640))  # CPU — high resolution for accuracy
        else:
            self.app.prepare(ctx_id=0, det_size=(640, 640))  # GPU

        print("[OK] Face Detector (InsightFace) initialized")

    def detect(self, frame):
        """
        Find all faces in frame.

        Args:
            frame: Camera frame (numpy.ndarray, BGR format).

        Returns:
            List of Face objects (InsightFace). Each contains:
                - bbox [x1, y1, x2, y2] — bounding box coordinates
                - embedding (512 numbers) — digital face fingerprint
                - det_score — detection confidence (0-1)
                - age, gender_5, gender — age and gender
        """
        if frame is None:
            return []

        faces = self.app.get(frame)

        # DEBUG — remove later
        if not faces:
            print("\r[NO FACE] searching...", end="", flush=True)
        else:
            print(f"\r[FACE FOUND] count={len(faces)}, score={faces[0].det_score:.2f}", end="", flush=True)

        if faces:
            self.detection_count += len(faces)

        return faces

    def detect_single_face(self, frame):
        """
        Find the ONE largest face in frame.

        Args:
            frame: Frame (numpy.ndarray).

        Returns:
            Face object or None if no faces found.
        """
        faces = self.detect(frame)
        if not faces:
            return None

        # Take face with largest bounding box area
        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

    def get_embedding(self, face):
        """
        Get embedding (digital fingerprint) of a face.

        Args:
            face: Face object from detect().

        Returns:
            numpy.ndarray: Array of 512 numbers (float32) or None.
        """
        if face is None:
            return None

        return face.embedding

    def get_all_embeddings(self, frame):
        """
        Get embeddings of all faces in frame.

        Args:
            frame: Frame (numpy.ndarray).

        Returns:
            Tuple (list_of_faces, list_of_embeddings).
        """
        faces = self.detect(frame)
        embeddings = [face.embedding for face in faces]

        return faces, embeddings

    def compare_faces(self, embedding1, embedding2):
        """
        Compare two faces by their embeddings using cosine distance.

        Args:
            embedding1: First face embedding (512 numbers).
            embedding2: Second face embedding (512 numbers).

        Returns:
            Tuple (is_match, distance).
                - is_match (bool): True if same person.
                - distance (float): Cosine distance (0 = identical, 2 = different).
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        cosine_similarity = dot_product / (norm1 * norm2)

        distance = 1 - cosine_similarity

        is_match = distance < self.tolerance

        return is_match, distance

    def find_best_match(self, unknown_embedding, known_encodings, known_names):
        """
        Find best match among known faces.

        Args:
            unknown_embedding: Unknown face embedding (512 numbers).
            known_encodings: List of known embeddings.
            known_names: List of names (parallel with known_encodings).

        Returns:
            Dict:
                - found (bool): Match found.
                - name (str): Name or "Unknown".
                - distance (float): Distance to best match.
                - confidence (float): Confidence (0-1).
        """
        if not known_encodings:
            return {
                "found": False,
                "name": "Unknown",
                "distance": 1.0,
                "confidence": 0.0,
            }

        best_distance = float("inf")
        best_match_idx = -1

        for idx, known_encoding in enumerate(known_encodings):
            _, distance = self.compare_faces(unknown_embedding, known_encoding)

            if distance < best_distance:
                best_distance = distance
                best_match_idx = idx

        if best_distance < self.tolerance and best_match_idx >= 0:
            confidence = 1 - best_distance
            return {
                "found": True,
                "name": known_names[best_match_idx],
                "distance": best_distance,
                "confidence": confidence,
            }

        return {
            "found": False,
            "name": "Unknown",
            "distance": best_distance,
            "confidence": 0.0,
        }

    def get_face_image(self, frame, face):
        """
        Crop face region from frame (with 10% padding).

        Args:
            frame: Full frame (numpy.ndarray).
            face: Face object from detect().

        Returns:
            numpy.ndarray: Cropped face image or None.
        """
        if face is None or frame is None:
            return None

        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # 10% padding around face
        padding_x = int((x2 - x1) * 0.1)
        padding_y = int((y2 - y1) * 0.1)

        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding_x)
        y1 = max(0, y1 - padding_y)
        x2 = min(w, x2 + padding_x)
        y2 = min(h, y2 + padding_y)

        return frame[y1:y2, x1:x2]

    def draw_detections(self, frame, faces, recognitions=None):
        """
        Draw bounding boxes around faces with names and confidence.

        Args:
            frame: Frame (numpy.ndarray).
            faces: List of Face objects.
            recognitions: List of recognition result dicts (optional).

        Returns:
            numpy.ndarray: Frame with drawn boxes.
        """
        display = frame.copy()

        for i, face in enumerate(faces):
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            if recognitions and i < len(recognitions):
                rec = recognitions[i]
                name = rec.get("name", f"Face #{i + 1}")
                conf = rec.get("confidence", face.det_score)

                if rec.get("found"):
                    color = (0, 255, 0)
                else:
                    color = (0, 0, 255)
            else:
                name = f"Face #{i + 1}"
                conf = face.det_score
                color = (0, 255, 0)

            label = f"{name} ({conf:.0%})"

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            text_y = y1 - 10 if y1 > 30 else y2 + 20
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                display,
                (x1, text_y - text_h - 5),
                (x1 + text_w, text_y + 5),
                color,
                -1,
            )

            cv2.putText(
                display,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.putText(
            display,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        return display

    def get_info(self):
        """Get detector statistics."""
        return {
            "model": self.model_name,
            "tolerance": self.tolerance,
            "total_detections": self.detection_count,
            "type": "InsightFace ArcFace",
        }


def test_face_detector():
    """
    Test InsightFace detector.

    Run: python face_detector.py
    """
    import sys

    print("\n" + "=" * 60)
    print("SafeSchool - Face Detector Test (InsightFace)")
    print("=" * 60 + "\n")

    detector = FaceDetector(model_name="buffalo_l", cpu=True, tolerance=0.55)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Cannot open camera!")
        sys.exit(1)

    print("[OK] Look at camera! InsightFace is searching...")
    print("   GREEN box = face found")
    print("   RED box = unknown (not in database)")
    print("   Press Q to quit\n")

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        faces = detector.detect(frame)

        if faces:
            display = detector.draw_detections(frame, faces)

            face = faces[0]
            embedding = detector.get_embedding(face)
            print(
                f"\rFaces found: {len(faces)} | "
                f"Embedding size: {len(embedding)} | "
                f"Confidence: {face.det_score:.2f}",
                end="",
            )
        else:
            display = frame.copy()
            cv2.putText(
                display,
                "No face - look at camera!",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        cv2.imshow("InsightFace Detection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    info = detector.get_info()
    print(f"\nStats:")
    print(f"   Model: {info['model']}")
    print(f"   Threshold: {info['tolerance']}")
    print(f"   Total detections: {info['total_detections']}")
    print("[OK] Test complete!\n")


if __name__ == "__main__":
    test_face_detector()
