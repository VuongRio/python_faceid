import argparse
import os
from typing import Optional

import cv2
import face_recognition

from face_utils import (
    KNOWN_FACES_DIR,
    add_image_for_person,
    delete_person,
    ensure_dirs,
    list_people,
    load_encodings,
    match_faces,
)


def enroll_from_image(name: str, image_path: str) -> None:
    count, added = add_image_for_person(image_path, name)
    if count == 0:
        print("No face detected in the provided image.")
    else:
        print(f"Detected {count} face(s). Added {added} encoding(s) for '{name}'.")


def capture_and_save_image(name: str, camera_index: int = 0) -> Optional[str]:
    ensure_dirs()
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Cannot open camera")
        return None
    print("Press 'c' to capture, 'q' to quit")
    saved_path: Optional[str] = None
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        cv2.imshow("Enroll - Press 'c' to capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            filename = f"{name.replace(' ', '_')}_capture.jpg"
            saved_path = os.path.join(KNOWN_FACES_DIR, filename)
            cv2.imwrite(saved_path, frame)
            print(f"Saved: {saved_path}")
            break
        if key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    return saved_path


def recognize_live(camera_index: int = 0, tolerance: float = 0.5) -> None:
    if not load_encodings():
        print("No known faces yet. Enroll someone first.")
        return
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    print("Press 'q' to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        for (top, right, bottom, left), enc in zip(locations, encodings):
            name, dist = match_faces(enc, tolerance=tolerance)
            label = f"{name} ({dist:.2f})" if name != "Unknown" else name
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 20), (right, bottom), color, -1)
            cv2.putText(frame, label, (left + 4, bottom - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Face Recognition", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ensure_dirs()
    parser = argparse.ArgumentParser(description="Simple Face Recognition CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enroll_img = sub.add_parser("enroll-image", help="Enroll from an existing image file")
    p_enroll_img.add_argument("name", type=str, help="Person name")
    p_enroll_img.add_argument("image", type=str, help="Path to image containing the face")

    p_enroll_cam = sub.add_parser("enroll-camera", help="Capture from webcam and enroll")
    p_enroll_cam.add_argument("name", type=str, help="Person name")
    p_enroll_cam.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")

    p_recognize = sub.add_parser("recognize", help="Live recognition from webcam")
    p_recognize.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    p_recognize.add_argument("--tolerance", type=float, default=0.5, help="Match tolerance (lower is stricter)")

    p_list = sub.add_parser("list", help="List enrolled people")

    p_delete = sub.add_parser("delete", help="Delete a person and their encodings")
    p_delete.add_argument("name", type=str, help="Person name")

    args = parser.parse_args()

    if args.cmd == "enroll-image":
        enroll_from_image(args.name, args.image)
    elif args.cmd == "enroll-camera":
        path = capture_and_save_image(args.name, camera_index=args.camera)
        if path:
            enroll_from_image(args.name, path)
    elif args.cmd == "recognize":
        recognize_live(camera_index=args.camera, tolerance=args.tolerance)
    elif args.cmd == "list":
        people = list_people()
        if not people:
            print("No known people yet.")
        else:
            for p in people:
                print(p)
    elif args.cmd == "delete":
        if delete_person(args.name):
            print(f"Deleted '{args.name}'.")
        else:
            print("Name not found.")


if __name__ == "__main__":
    main()


