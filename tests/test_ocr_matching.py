
import cv2
import numpy as np
import pytest

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    match_glyph,
    prepare_template_bank
)


@pytest.fixture(scope="module")
def template_data():
    templates = generate_templates()
    bank = prepare_template_bank(templates)
    return templates, bank


def legacy_match_glyph(glyph, templates, top_k=3):
    """Original OpenCV matching implementation."""

    scores = []

    for letter, variants in templates.items():
        best_score = -1.0

        for template in variants:
            result = cv2.matchTemplate(
                glyph,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            score = float(result[0, 0])

            if np.isfinite(score):
                best_score = max(best_score, score)

        scores.append((letter, best_score))

    scores.sort(key=lambda item: item[1], reverse=True)

    return scores[:top_k]


@pytest.mark.parametrize("letter", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
def test_optimized_matching_matches_legacy(template_data, letter):
    templates, bank = template_data

    # Use one generated template as a test glyph
    glyph = templates[letter][0]

    old_result = legacy_match_glyph(
        glyph,
        templates,
        top_k=3
    )

    new_result = match_glyph(
        glyph,
        templates,
        top_k=3,
        prepared_templates=bank
    )

    old_letters = [item[0] for item in old_result]
    new_letters = [item[0] for item in new_result]

    assert old_letters == new_letters

    old_scores = np.array([item[1] for item in old_result])
    new_scores = np.array([item[1] for item in new_result])

    np.testing.assert_allclose(
        old_scores,
        new_scores,
        rtol=1e-5,
        atol=1e-6
    )


def test_prepared_bank_contains_all_templates(template_data):
    templates, bank = template_data

    expected_count = sum(
        len(variants) for variants in templates.values()
    )

    assert bank["centered_templates"].shape[0] == expected_count
    assert len(bank["letters"]) == 26
