
import cv2
import pytest

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    prepare_template_bank,
    match_glyph
)


@pytest.fixture(scope="module")
def template_data():
    templates = generate_templates()
    bank = prepare_template_bank(templates)
    return templates, bank


@pytest.mark.parametrize(
    "angle,rotation_code",
    [
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE)
    ]
)
@pytest.mark.parametrize("letter", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
def test_rotation_invariant_matching(
    template_data,
    letter,
    angle,
    rotation_code
):
    templates, bank = template_data

    original_glyph = templates[letter][0]

    rotated_glyph = cv2.rotate(
        original_glyph,
        rotation_code
    )

    predictions = match_glyph(
        rotated_glyph,
        templates,
        top_k=1,
        prepared_templates=bank,
        rotation_invariant=True
    )

    assert predictions[0][0] == letter


def test_normal_matching_remains_unchanged(template_data):
    templates, bank = template_data

    glyph = templates["A"][0]

    normal = match_glyph(
        glyph,
        templates,
        prepared_templates=bank
    )

    explicit_normal = match_glyph(
        glyph,
        templates,
        prepared_templates=bank,
        rotation_invariant=False
    )

    assert normal == explicit_normal
