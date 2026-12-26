
import cv2
import numpy as np


FONT_STYLES = {
    "simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "duplex": cv2.FONT_HERSHEY_DUPLEX,
    "complex": cv2.FONT_HERSHEY_COMPLEX,
    "triplex": cv2.FONT_HERSHEY_TRIPLEX,
}


def normalize_glyph(binary_glyph, output_size=32):
    """
    Preserve glyph aspect ratio and center it in a square canvas.
    Input: white glyph on black background.
    """
    if binary_glyph is None or binary_glyph.size == 0:
        raise ValueError("Glyph cannot be empty")

    ys, xs = np.where(binary_glyph > 0)

    if len(xs) == 0:
        raise ValueError("No foreground pixels found")

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    cropped = binary_glyph[y1:y2, x1:x2]

    h, w = cropped.shape
    inner_size = output_size - 4

    scale = min(inner_size / w, inner_size / h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )

    canvas = np.zeros(
        (output_size, output_size),
        dtype=np.uint8
    )

    x_offset = (output_size - new_w) // 2
    y_offset = (output_size - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas



def generate_templates(output_size=32):
    """
    Generate multiple templates for each English uppercase letter.

    4 font styles × 4 scales × 3 thicknesses = 48 templates per letter.
    Total: 26 × 48 = 1248 templates.
    """

    templates = {}

    scales = [1.5, 1.8, 2.1, 2.4]
    thicknesses = [1, 2, 3]

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        templates[letter] = []

        for font_name, font_face in FONT_STYLES.items():
            for scale in scales:
                for thickness in thicknesses:

                    canvas = np.zeros((80, 80), dtype=np.uint8)

                    cv2.putText(
                        canvas,
                        letter,
                        (5, 65),
                        font_face,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_AA
                    )

                    _, binary = cv2.threshold(
                        canvas,
                        127,
                        255,
                        cv2.THRESH_BINARY
                    )

                    normalized = normalize_glyph(
                        binary,
                        output_size
                    )

                    templates[letter].append(normalized)

    return templates


def save_templates(templates, output_dir):
    """
    Save generated templates for inspection.
    """
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for letter, variants in templates.items():
        for index, template in enumerate(variants):
            path = output_dir / f"{letter}_{index}.png"
            cv2.imwrite(str(path), template)
