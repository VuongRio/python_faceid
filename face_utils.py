import os
import pickle
from typing import Dict, List, Tuple

import face_recognition
import numpy as np


ENCODINGS_PATH = os.path.join("data", "encodings.pkl")
KNOWN_FACES_DIR = os.path.join("known_faces")


def ensure_dirs() -> None:
    os.makedirs(os.path.dirname(ENCODINGS_PATH), exist_ok=True)
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)


def load_encodings() -> Dict[str, List[np.ndarray]]:
    ensure_dirs()
    if not os.path.exists(ENCODINGS_PATH):
        return {}
    with open(ENCODINGS_PATH, "rb") as f:
        raw = pickle.load(f)
    decoded: Dict[str, List[np.ndarray]] = {}
    for name, vectors in raw.items():
        decoded[name] = [np.asarray(v, dtype=np.float32) for v in vectors]
    return decoded


def save_encodings(name_to_encodings: Dict[str, List[np.ndarray]]) -> None:
    ensure_dirs()
    serializable = {
        name: [enc.astype(np.float32).tolist() for enc in enc_list]
        for name, enc_list in name_to_encodings.items()
    }
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(serializable, f)


def add_image_for_person(image_path: str, person_name: str) -> Tuple[int, int]:
    image = face_recognition.load_image_file(image_path)
    boxes = face_recognition.face_locations(image)
    if not boxes:
        return 0, 0
    encodings = face_recognition.face_encodings(image, known_face_locations=boxes)
    known = load_encodings()
    known.setdefault(person_name, [])
    before = len(known[person_name])
    known[person_name].extend(encodings)
    save_encodings(known)
    return len(encodings), len(known[person_name]) - before


def delete_person(person_name: str) -> bool:
    known = load_encodings()
    if person_name not in known:
        return False
    del known[person_name]
    save_encodings(known)
    return True


def list_people() -> List[str]:
    known = load_encodings()
    return sorted(list(known.keys()))


def match_faces(unknown_encoding: np.ndarray, tolerance: float = 0.5) -> Tuple[str, float]:
    known = load_encodings()
    if not known:
        return "Unknown", 1.0
    labels: List[str] = []
    vectors: List[np.ndarray] = []
    for name, encs in known.items():
        for enc in encs:
            labels.append(name)
            vectors.append(enc)
    if not vectors:
        return "Unknown", 1.0
    distances = face_recognition.face_distance(vectors, unknown_encoding)
    idx = int(np.argmin(distances))
    best_distance = float(distances[idx])
    best_label = labels[idx]
    if best_distance <= tolerance:
        return best_label, best_distance
    return "Unknown", best_distance


