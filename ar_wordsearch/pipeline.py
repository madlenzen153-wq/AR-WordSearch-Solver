
import cv2

from ar_wordsearch.grid.detector import get_quad_candidates
from ar_wordsearch.grid.rectifier import rectify_grid
from ar_wordsearch.grid.dimension import infer_grid_dimensions
from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import prepare_template_bank
from ar_wordsearch.search.engine import load_words


class WordSearchPipeline:

    def __init__(self, words_path, output_size=800):
        self.last_dimension_size = None
        self.words = load_words(words_path)
        self.output_size = output_size

        print("Generating OCR templates...")
        self.templates = generate_templates()

        print("Preparing OCR template bank...")
        self.prepared_templates = prepare_template_bank(
            self.templates
        )

    def process_image(self, image):
        if image is None or image.size == 0:
            raise ValueError("Input image cannot be empty")

        # 1. Preprocessing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(blurred, 50, 150)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (3, 3)
        )

        closed = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel
        )

        # 2. Grid detection
        candidates = get_quad_candidates(
            closed,
            min_area=image.shape[0] * image.shape[1] * 0.02
        )

        if not candidates:
            return {
                "success": False,
                "reason": "No grid candidate detected"
            }

        
        # 3. Perspective correction
        # Try candidates from largest to smallest.
        # Skip candidates with invalid corners.
        warped = None
        H = None
        H_inv = None
        refined_corners = None
        selected_candidate = None
        rejected_candidates = []

        for candidate in candidates:
            try:
                candidate_warped, candidate_H, candidate_H_inv, candidate_corners = (
                    rectify_grid(
                        gray,
                        candidate["corners"],
                        output_size=self.output_size
                    )
                )

                warped = candidate_warped
                H = candidate_H
                H_inv = candidate_H_inv
                refined_corners = candidate_corners
                selected_candidate = candidate
                break

            except (ValueError, cv2.error) as exc:
                rejected_candidates.append(str(exc))
                continue

        if selected_candidate is None:
            return {
                "success": False,
                "reason": (
                    "No valid grid candidate. "
                    + "; ".join(rejected_candidates)
                )
            }


        
        # 4. Automatic dimension inference
        if self.last_dimension_size is None:
            best, all_results = infer_grid_dimensions(
                warped=warped,
                templates=self.templates,
                words=self.words,
                prepared_templates=self.prepared_templates
            )
        else:
            size = self.last_dimension_size

            best, all_results = infer_grid_dimensions(
                warped=warped,
                templates=self.templates,
                words=self.words,
                prepared_templates=self.prepared_templates,
                min_size=size,
                max_size=size
            )

            # If confidence or word detection is weak,
            # retry all supported dimensions.
            if (
                best["mean_confidence"] < 0.80
                or best["word_coverage"] < 0.50
            ):
                best, all_results = infer_grid_dimensions(
                    warped=warped,
                    templates=self.templates,
                    words=self.words,
                    prepared_templates=self.prepared_templates
                )

        self.last_dimension_size = best["size"]

        return {
            "success": True,
            "original": image,
            "warped": warped,
            "homography": H,
            "inverse_homography": H_inv,
            "corners": refined_corners,
            "dimensions": best["size"],
            "grid": best["grid"],
            "found": best["found"],
            "not_found": best["not_found"],
            "corrections": best.get("corrections", []),
            "confidence": best["mean_confidence"],
            "dimension_score": best["score"],
            "all_dimension_results": all_results
        }
