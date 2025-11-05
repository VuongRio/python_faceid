# Python Face Recognition (Windows-friendly)

This is a minimal face recognition app using your webcam.

## Requirements
- Python 3.9–3.12 (64-bit recommended)
- Windows 10/11

Install dependencies:

```bash
pip install -r requirements.txt
```

Note: If `face_recognition` installation fails due to `dlib`, install a prebuilt wheel for your Python version/architecture, then re-run `pip install -r requirements.txt`.

## Project structure
- `app.py`: CLI tool to enroll and recognize faces
- `face_utils.py`: utilities for encodings and matching
- `known_faces/`: captured or provided images for enrollment
- `data/encodings.pkl`: serialized known encodings

## Usage

- Enroll from an existing image:
```bash
python app.py enroll-image "Your Name" path/to/image.jpg
```

- Enroll by capturing from camera (press `c` to capture, `q` to cancel):
```bash
python app.py enroll-camera "Your Name" --camera 0
```

- List enrolled people:
```bash
python app.py list
```

- Delete a person:
```bash
python app.py delete "Your Name"
```

- Run live recognition (press `q` to quit):
```bash
python app.py recognize --camera 0 --tolerance 0.5
```

Lower `--tolerance` means stricter matching (0.4–0.6 are typical values).

## Tips
- Use well-lit, front-facing images for enrollment.
- Add multiple images per person (different angles/lighting) for better accuracy.
- If your laptop has multiple cameras, adjust `--camera` index.

## Troubleshooting
- If OpenCV window doesn't show, make sure you're running in a desktop session, not headless.
- If no faces are detected, verify the image contains a clear, unobstructed face.


