"""
SafeSchool - Face Recognizer Module (InsightFace)
==================================================
Face recognition by name using InsightFace ArcFace.

Accuracy: ~99.5% on LFW
No training required — only embedding comparison (512 numbers).

Architecture:
    FaceDetector  — face detection, getting embeddings
    FaceRecognizer — loading student database, comparison
"""

import os
import sys
import glob
import time
import pickle

import cv2
import numpy as np


class FaceRecognizer:
    """
    Face recognition class (WHO is it?).

    How it works:
    1. Loads student photos from folder -> gets embeddings (512 numbers)
    2. On new detection -> compares embedding with database
    3. If cosine distance < threshold -> RECOGNIZED

    Usage:
    - External: pass ready embedding from FaceDetector
    - Autonomous: pass image (will run detection internally)
    """

    def __init__(self, photos_dir="data/students_photos/",
                 threshold=0.55,
                 encoding_file="data/face_encodings.pkl"):
        """
        Initialize recognizer.

        Args:
            photos_dir: Folder with student photos.
            threshold: Recognition threshold (0.3-0.7). Lower = stricter.
            encoding_file: Embedding cache file.
        """
        self.photos_dir = photos_dir
        self.threshold = threshold
        self.encoding_file = encoding_file

        # Known faces database
        self.known_names = []
        self.known_encodings = []
        self.known_metadata = []

        # Shared InsightFace app (set by set_app)
        self.app = None

        self.is_loaded = False
        print("[OK] Face Recognizer initialized")

    def set_app(self, insightface_app):
        """
        Set shared InsightFace app from FaceDetector.

        This avoids loading the model twice — saves ~400MB RAM.

        Args:
            insightface_app: FaceAnalysis instance from FaceDetector.
        """
        self.app = insightface_app
        print("[OK] Face Recognizer: using shared InsightFace model")

    # =========================================================================
    # LOAD STUDENT DATABASE
    # =========================================================================

    def load_training_data(self, force_reload=False):
        """
        Load student database from photos.

        Args:
            force_reload: Ignore cache and reload.

        Returns:
            True if at least one record loaded.
        """
        if not force_reload and os.path.exists(self.encoding_file):
            try:
                return self._load_encodings_from_cache()
            except Exception as e:
                print(f"[WARN] Cache corrupted, reloading: {e}")

        print(f"\n[INFO] Loading photos from: {self.photos_dir}")

        if not os.path.exists(self.photos_dir):
            print(f"[ERROR] Folder not found: {self.photos_dir}")
            return False

        if self.app is None:
            print("[ERROR] No InsightFace app! Call set_app() first.")
            return False

        # Find all photos (use set to dedup on macOS case-insensitive fs)
        photo_files = set()
        for pattern in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
            for f in glob.glob(os.path.join(self.photos_dir, pattern)):
                photo_files.add(f)

        photo_files = sorted(photo_files)

        if not photo_files:
            print("[WARN] No photos found!")
            return False

        print(f"   Found files: {len(photo_files)}\n")

        # Clear database
        self.known_names = []
        self.known_encodings = []
        self.known_metadata = []

        success_count = 0
        for photo_path in photo_files:
            try:
                if self._process_student_photo(photo_path):
                    success_count += 1
            except Exception as e:
                print(f"   [ERROR] {os.path.basename(photo_path)}: {e}")

        if success_count == 0:
            print("\n[ERROR] No photos processed!")
            return False

        self.is_loaded = True
        self._save_encodings_to_cache()
        self._print_database()

        print(f"\n[OK] Database loaded: {success_count} students!\n")
        return True

    def _process_student_photo(self, photo_path):
        """
        Process one student photo: find face, get embedding.

        Args:
            photo_path: Path to photo file.

        Returns:
            True if face found and processed.
        """
        filename = os.path.basename(photo_path)
        name = os.path.splitext(filename)[0]

        image = cv2.imread(photo_path)
        if image is None:
            print(f"   [ERROR] Cannot read: {filename}")
            return False

        faces = self.app.get(image)

        if len(faces) == 0:
            print(f"   [WARN] No face found: {filename}")
            return False

        if len(faces) > 1:
            print(f"   [WARN] {len(faces)} faces found, taking first: {filename}")

        face = faces[0]
        embedding = face.embedding

        self.known_names.append(name)
        self.known_encodings.append(embedding)
        self.known_metadata.append({
            "photo_path": photo_path,
            "confidence": float(face.det_score),
        })

        print(f"   [OK] Loaded: {name} (embedding: {len(embedding)} nums)")
        return True

    # =========================================================================
    # RECOGNITION
    # =========================================================================

    def recognize(self, face_image_or_embedding):
        """
        Recognize face — WHO is it?

        Args:
            face_image_or_embedding:
                - numpy.ndarray shape (512,) — ready embedding
                - numpy.ndarray shape (H, W, 3) — face image

        Returns:
            Dict or None:
                {
                    "name": str,
                    "confidence": float,
                    "distance": float,
                    "is_known": bool,
                    "match_index": int
                }
        """
        if not self.is_loaded or not self.known_encodings:
            print("[ERROR] Database not loaded!")
            return None

        try:
            embedding = self._resolve_embedding(face_image_or_embedding)
            if embedding is None:
                return None

            return self._find_best_match(embedding)

        except Exception as e:
            print(f"[ERROR] Recognition error: {e}")
            return None

    def _resolve_embedding(self, face_image_or_embedding):
        """
        Determine if input is image or embedding, return embedding.

        Returns:
            numpy.ndarray(512,) or None.
        """
        data = face_image_or_embedding

        if not isinstance(data, np.ndarray):
            return None

        # 1D array (512,) — already an embedding
        if data.ndim == 1:
            return data

        # 2D/3D array — an image
        if data.ndim >= 2:
            if self.app is None:
                print("[ERROR] No InsightFace app for image processing!")
                return None
            faces = self.app.get(data)
            if not faces:
                return None
            return faces[0].embedding

        return None

    def _find_best_match(self, unknown_embedding):
        """Find best match among known faces."""
        best_distance = float("inf")
        best_idx = -1

        for idx, known_encoding in enumerate(self.known_encodings):
            distance = self._cosine_distance(unknown_embedding, known_encoding)

            if distance < best_distance:
                best_distance = distance
                best_idx = idx

        is_known = best_distance < self.threshold
        confidence = max(0.0, 1.0 - best_distance)

        if is_known and best_idx >= 0:
            name = self.known_names[best_idx]
        else:
            name = "Unknown"

        return {
            "name": name,
            "confidence": confidence,
            "distance": best_distance,
            "is_known": is_known,
            "match_index": best_idx if is_known else -1,
        }

    @staticmethod
    def _cosine_distance(embedding1, embedding2):
        """Cosine distance between two embeddings."""
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 1.0

        cosine_similarity = dot_product / (norm1 * norm2)
        return 1.0 - cosine_similarity

    # =========================================================================
    # DATABASE MANAGEMENT
    # =========================================================================

    def get_student_name(self, recognition_result):
        """Get formatted display string."""
        if recognition_result is None:
            return "Unknown"

        name = recognition_result["name"]
        conf = recognition_result["confidence"] * 100
        return f"{name} ({conf:.0f}%)"

    def add_student(self, photo_path, name=None):
        """Add new student to database."""
        if name is None:
            name = os.path.splitext(os.path.basename(photo_path))[0]

        try:
            if self.app is None:
                print("[ERROR] No InsightFace app!")
                return False

            image = cv2.imread(photo_path)
            if image is None:
                print(f"[ERROR] Cannot read: {photo_path}")
                return False

            faces = self.app.get(image)
            if not faces:
                print(f"[ERROR] No face found: {photo_path}")
                return False

            self.known_names.append(name)
            self.known_encodings.append(faces[0].embedding)
            self.known_metadata.append({"photo_path": photo_path})

            self._save_encodings_to_cache()
            self.is_loaded = True

            print(f"[OK] Student added: {name}")
            return True

        except Exception as e:
            print(f"[ERROR] Add error: {e}")
            return False

    def remove_student(self, name):
        """Remove student from database."""
        if name in self.known_names:
            idx = self.known_names.index(name)
            self.known_names.pop(idx)
            self.known_encodings.pop(idx)
            self.known_metadata.pop(idx)
            self._save_encodings_to_cache()
            print(f"[OK] Student removed: {name}")
            return True
        return False

    # =========================================================================
    # CACHE
    # =========================================================================

    def _save_encodings_to_cache(self):
        """Save embeddings to cache file."""
        encoding_dir = os.path.dirname(self.encoding_file)
        if encoding_dir:
            os.makedirs(encoding_dir, exist_ok=True)

        data = {
            "names": self.known_names,
            "encodings": self.known_encodings,
            "metadata": self.known_metadata,
        }

        with open(self.encoding_file, "wb") as f:
            pickle.dump(data, f)

    def _load_encodings_from_cache(self):
        """Load embeddings from cache file."""
        with open(self.encoding_file, "rb") as f:
            data = pickle.load(f)

        self.known_names = data["names"]
        self.known_encodings = data["encodings"]
        self.known_metadata = data.get("metadata", [])
        self.is_loaded = True

        print(f"[OK] Database loaded from cache: {len(self.known_names)} students")
        self._print_database()
        return True

    # =========================================================================
    # DISPLAY
    # =========================================================================

    def _print_database(self):
        """Show loaded student database."""
        print(f"\nSTUDENTS DATABASE ({len(self.known_names)} people):")
        print("-" * 40)
        for i, name in enumerate(self.known_names):
            print(f"   {i + 1}. {name}")
        print("-" * 40)

    def get_info(self):
        """Recognizer info."""
        return {
            "total_students": len(self.known_names),
            "threshold": self.threshold,
            "is_loaded": self.is_loaded,
        }
