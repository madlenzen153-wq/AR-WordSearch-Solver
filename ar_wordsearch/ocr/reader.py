
import cv2
import numpy as np

from ar_wordsearch.ocr.templates import normalize_glyph


def extract_glyph(cell_image, margin_ratio=0.12):
    """
    Extract the letter from the central region of a cell.
    """
    if cell_image is None or cell_image.size == 0:
        raise ValueError("Cell image cannot be empty")

    if len(cell_image.shape) == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell_image.copy()

    height, width = gray.shape

    mx = int(width * margin_ratio)
    my = int(height * margin_ratio)

    gray = gray[my:height-my, mx:width-mx]

    if gray.size == 0:
        raise ValueError("Invalid inner cell region")

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((2, 2), dtype=np.uint8)
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    if count <= 1:
        raise ValueError("No letter component found")

    center_x = width / 2 - mx
    center_y = height / 2 - my

    candidates = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area < 5:
            continue

        component_center = centroids[i]

        distance = np.linalg.norm(
            component_center - [center_x, center_y]
        )

        score = area / (1.0 + distance)
        candidates.append((score, i))

    if not candidates:
        raise ValueError("No valid letter component found")

    _, best_id = max(candidates, key=lambda item: item[0])

    glyph = np.zeros_like(binary)
    glyph[labels == best_id] = 255

    return normalize_glyph(glyph, 32)


def prepare_template_bank(templates):
    """
    Prepare all templates once for fast vectorized matching.

    This implements the mathematical equivalent of
    cv2.TM_CCOEFF_NORMED for equal-sized images.
    """

    letters = []
    template_vectors = []
    offsets = []

    current_index = 0

    for letter, variants in templates.items():
        start_index = current_index

        for template in variants:
            if template.shape != (32, 32):
                raise ValueError(
                    f"Template for {letter} must be 32x32"
                )

            vector = template.astype(np.float32).reshape(-1)

            template_vectors.append(vector)
            current_index += 1

        if current_index > start_index:
            letters.append(letter)
            offsets.append((start_index, current_index))

    if not template_vectors:
        raise ValueError("No templates provided")

    matrix = np.stack(template_vectors)

    means = matrix.mean(axis=1, keepdims=True)
    centered = matrix - means

    norms = np.linalg.norm(centered, axis=1)

    return {
        "letters": letters,
        "centered_templates": centered,
        "template_norms": norms,
        "offsets": offsets
    }



def match_glyph(
    glyph,
    templates,
    top_k=3,
    prepared_templates=None,
    rotation_invariant=False
):
    """
    Fast vectorized template matching.

    When rotation_invariant=True, tests the glyph at
    0, 90, 180 and 270 degrees and keeps the best score
    for each letter.
    """

    if glyph.shape != (32, 32):
        raise ValueError("Glyph must be normalized to 32x32")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    if prepared_templates is None:
        prepared_templates = prepare_template_bank(templates)

    matrix = prepared_templates["centered_templates"]
    template_norms = prepared_templates["template_norms"]

    letters = prepared_templates["letters"]
    offsets = prepared_templates["offsets"]

    def calculate_scores(current_glyph):
        vector = current_glyph.astype(np.float32).reshape(-1)

        centered_glyph = vector - vector.mean()
        glyph_norm = np.linalg.norm(centered_glyph)

        if glyph_norm == 0:
            raise ValueError("Glyph has no variation")

        denominators = template_norms * glyph_norm
        numerators = matrix @ centered_glyph

        valid = denominators > 0

        all_scores = np.full(
            len(template_norms),
            -1.0,
            dtype=np.float32
        )

        all_scores[valid] = (
            numerators[valid] / denominators[valid]
        )

        current_scores = {}

        for letter, (start, end) in zip(letters, offsets):
            current_scores[letter] = float(
                np.max(all_scores[start:end])
            )

        return current_scores

    # Normal matching: one orientation only.
    if not rotation_invariant:
        scores = calculate_scores(glyph)

    else:
        # Test all four orientations.
        rotated_glyphs = [
            glyph,
            cv2.rotate(glyph, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(glyph, cv2.ROTATE_180),
            cv2.rotate(glyph, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ]

        scores = {
            letter: -1.0
            for letter in letters
        }

        for rotated in rotated_glyphs:
            current_scores = calculate_scores(rotated)

            for letter, score in current_scores.items():
                scores[letter] = max(
                    scores[letter],
                    score
                )

    ranked_scores = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_scores[:top_k]


def recognize_cell(
    cell_image,
    templates,
    top_k=3,
    prepared_templates=None,
    rotation_invariant=False
):
    """
    Extract and recognize a letter from one cell.

    Reuses a prepared template bank when provided.
    Rotation invariance is optional.
    """

    glyph = extract_glyph(cell_image)

    predictions = match_glyph(
        glyph,
        templates,
        top_k=top_k,
        prepared_templates=prepared_templates,
        rotation_invariant=rotation_invariant
    )

    return predictions, glyph
