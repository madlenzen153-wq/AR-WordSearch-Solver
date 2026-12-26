
from pathlib import Path
from typing import Optional, Union

import cv2


class VideoSource:
    """
    Unified input source for:
    1. Webcam (e.g. 0)
    2. Video file (e.g. "video.mp4")
    3. Directory containing images
    """

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
    }

    def __init__(
        self,
        source: Union[int, str],
        width: int = 1280,
        height: int = 720,
    ):
        self.source = source
        self.width = width
        self.height = height

        self.capture: Optional[cv2.VideoCapture] = None
        self.image_paths = []
        self.image_index = 0
        self.is_image_sequence = False
        self.closed = False

        self._open_source()

    def _open_source(self):
        # Case 1: A directory containing images
        if isinstance(self.source, str) and Path(self.source).is_dir():
            folder = Path(self.source)

            self.image_paths = sorted(
                p for p in folder.iterdir()
                if p.suffix.lower() in self.IMAGE_EXTENSIONS
            )

            if not self.image_paths:
                raise ValueError(
                    f"No supported images found in: {folder}"
                )

            self.is_image_sequence = True
            return

        # Case 2: Webcam or video file
        if isinstance(self.source, int):
            if self.source == 0:
                self.capture = cv2.VideoCapture(
                    self.source, cv2.CAP_DSHOW
                )
            else:
                self.capture = cv2.VideoCapture(self.source)
        else:
            self.capture = cv2.VideoCapture(str(self.source))

        if not self.capture.isOpened():
            self.release()
            raise RuntimeError(
                f"Could not open video source: {self.source}"
            )

        # Request camera resolution (the camera may choose another size)
        if isinstance(self.source, int):
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        """
        Returns:
            success: True if a frame was read.
            frame: The image, or None at the end of the source.
        """
        if self.closed:
            return False, None

        if self.is_image_sequence:
            while self.image_index < len(self.image_paths):
                image_path = self.image_paths[self.image_index]
                self.image_index += 1

                frame = cv2.imread(str(image_path))

                if frame is not None:
                    return True, frame

                print(f"[WARNING] Could not read image: {image_path}")

            return False, None

        if self.capture is None:
            return False, None

        return self.capture.read()
    
    def get_resolution(self):
        if self.is_image_sequence:
            return None

        if self.capture is None:
            return None

        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        return width, height

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
