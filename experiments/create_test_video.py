
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = PROJECT_ROOT / "data" / "example_1.png"
video_path = PROJECT_ROOT / "test_video.mp4"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

height, width = image.shape[:2]

fps = 15
duration_seconds = 5

writer = cv2.VideoWriter(
    str(video_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create video")

for _ in range(fps * duration_seconds):
    writer.write(image)

writer.release()

print(f"Video created: {video_path}")
