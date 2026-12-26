
import logging

from ar_wordsearch.ocr.reader import recognize_cell
from ar_wordsearch.search.engine import (
    DIRECTIONS,
    SearchMatch,
    search_words,
)


logger = logging.getLogger(__name__)


def find_probable_word(grid, predictions_grid, word):
    """
    Find a word using OCR top-3 predictions.
    Allows at most one uncertain cell per word.
    Does not modify the original OCR grid.
    """

    rows = len(grid)
    cols = len(grid[0])
    word = word.strip().upper()

    best_match = None
    best_score = float("-inf")

    for r in range(rows):
        for c in range(cols):

            for direction_name, (dr, dc) in DIRECTIONS.items():

                end_r = r + (len(word) - 1) * dr
                end_c = c + (len(word) - 1) * dc

                if not (
                    0 <= end_r < rows
                    and 0 <= end_c < cols
                ):
                    continue

                cells = []
                corrections = []
                scores = []
                valid = True

                for i, expected_letter in enumerate(word):
                    current_r = r + i * dr
                    current_c = c + i * dc

                    predictions = predictions_grid[current_r][current_c]

                    prediction_dict = dict(predictions)

                    if expected_letter not in prediction_dict:
                        valid = False
                        break

                    best_letter, best_confidence = predictions[0]
                    expected_confidence = prediction_dict[expected_letter]

                    if best_letter != expected_letter:

                        # Allow only one corrected cell.
                        if len(corrections) >= 1:
                            valid = False
                            break

                        # Require a sufficiently strong alternative.
                        if expected_confidence < 0.80:
                            valid = False
                            break

                        # Reject alternatives too far from the best prediction.
                        if best_confidence - expected_confidence > 0.04:
                            valid = False
                            break

                        corrections.append({
                            "row": current_r,
                            "col": current_c,
                            "from": best_letter,
                            "to": expected_letter,
                            "confidence": expected_confidence,
                        })

                    cells.append((current_r, current_c))
                    scores.append(expected_confidence)

                if not valid or not corrections:
                    continue

                average_score = sum(scores) / len(scores)

                if average_score > best_score:
                    best_score = average_score

                    best_match = {
                        "match": SearchMatch(
                            word=word,
                            start=(r, c),
                            end=(end_r, end_c),
                            direction=direction_name,
                            cells=cells,
                        ),
                        "corrections": corrections,
                        "score": average_score,
                    }

    return best_match


def evaluate_dimension(
    warped,
    size,
    templates,
    words,
    prepared_templates,
    rotation_invariant=False
):
    """
    Evaluate one square grid dimension using OCR confidence
    and exact/probabilistic word detection.
    """

    height, width = warped.shape[:2]

    grid = []
    predictions_grid = []
    confidences = []
    failed_cells = 0

    for row in range(size):
        row_letters = []
        row_predictions = []

        y1 = round(row * height / size)
        y2 = round((row + 1) * height / size)

        for col in range(size):
            x1 = round(col * width / size)
            x2 = round((col + 1) * width / size)

            cell = warped[y1:y2, x1:x2]

            try:
                predictions, _ = recognize_cell(
                    cell,
                    templates,
                    top_k=3,
                    prepared_templates=prepared_templates,
                    rotation_invariant=rotation_invariant
                )

                best_letter, confidence = predictions[0]

                row_letters.append(best_letter)
                row_predictions.append(predictions)
                confidences.append(confidence)

            except (ValueError, IndexError):
                row_letters.append("?")
                row_predictions.append([])
                failed_cells += 1

        grid.append(row_letters)
        predictions_grid.append(row_predictions)

    # First perform the original exact search.
    found, not_found = search_words(grid, words)

    exact_words = {match.word for match in found}
    corrected_matches = []
    corrections = []

    # Try probabilistic matching only for missing words.
    for word in not_found:

        result = find_probable_word(
            grid,
            predictions_grid,
            word
        )

        if result is not None:
            corrected_matches.append(result["match"])
            corrections.extend(result["corrections"])

    found.extend(corrected_matches)

    corrected_words = {
        match.word for match in corrected_matches
    }

    not_found = [
        word for word in not_found
        if word not in corrected_words
    ]

    mean_confidence = (
        sum(confidences) / len(confidences)
        if confidences else -1.0
    )

    word_coverage = (
        len(found) / len(words)
        if words else 0.0
    )

    # Slightly penalize corrected matches to avoid
    # preferring a dimension based on uncertain words.
    correction_penalty = (
        0.03 * len(corrected_matches) / len(words)
        if words else 0.0
    )

    score = (
        0.65 * mean_confidence
        + 0.35 * word_coverage
        - 0.01 * failed_cells
        - correction_penalty
    )

    return {
        "size": size,
        "grid": grid,
        "found": found,
        "not_found": not_found,
        "mean_confidence": mean_confidence,
        "word_coverage": word_coverage,
        "failed_cells": failed_cells,
        "score": score,
        "corrected_matches": corrected_matches,
        "corrections": corrections,
    }


def infer_grid_dimensions(
    warped,
    templates,
    words,
    prepared_templates=None,
    min_size=8,
    max_size=16,
    rotation_invariant=False
):
    """
    Try square dimensions from min_size to max_size
    and return the highest-scoring candidate.
    """

    if warped is None or warped.size == 0:
        raise ValueError("Warped image cannot be empty")

    if min_size < 8 or max_size > 16 or min_size > max_size:
        raise ValueError("Supported dimensions are between 8 and 16")

    if prepared_templates is None:
        from ar_wordsearch.ocr.reader import prepare_template_bank

        prepared_templates = prepare_template_bank(templates)

    results = []

    for size in range(min_size, max_size + 1):

        result = evaluate_dimension(
            warped=warped,
            size=size,
            templates=templates,
            words=words,
            prepared_templates=prepared_templates,
            rotation_invariant=rotation_invariant
        )

        results.append(result)

        logger.debug(
            f"{size}x{size} | "
            f"confidence={result['mean_confidence']:.4f} | "
            f"words={len(result['found'])}/{len(words)} | "
            f"corrected={len(result['corrected_matches'])} | "
            f"score={result['score']:.4f}"
        )

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[0], results
