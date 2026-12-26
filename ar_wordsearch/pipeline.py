
import cv2
import numpy as np

from ar_wordsearch.grid.detector import get_quad_candidates
from ar_wordsearch.grid.rectifier import rectify_grid
from ar_wordsearch.grid.dimension import infer_grid_dimensions
from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import prepare_template_bank
from ar_wordsearch.search.engine import load_words


class WordSearchPipeline:

    def __init__(self, words_path, output_size=800):
        self.last_rotation = 0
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

        
        # Keep the three largest distinct quads (a thick frame line yields
        # two nearly identical contours), then try the smaller ones first.
        unique = []
        for candidate in candidates:
            if all(
                np.abs(candidate["corners"] - other["corners"]).max() > 20
                for other in unique
            ):
                unique.append(candidate)
        unique = unique[:3][::-1]

        # 3 + 4. Try each orientation of each candidate and keep the best.
        rotations = [self.last_rotation] + [
            k for k in range(4) if k != self.last_rotation
        ]
        best_result = None

        for k in rotations:
            for candidate in unique:
                try:
                    warped, H, H_inv, corners = rectify_grid(
                        gray,
                        np.roll(candidate["corners"], -k, axis=0),
                        output_size=self.output_size
                    )
                except (ValueError, cv2.error):
                    continue

                best, all_results = infer_grid_dimensions(
                    warped=warped,
                    templates=self.templates,
                    words=self.words,
                    prepared_templates=self.prepared_templates
                )

                # Rejection: a real grid contains listed words,
                # or is read with very high confidence.
                confidence = best["mean_confidence"]
                if not (
                    (best["found"] and confidence >= 0.70)
                    or confidence >= 0.90
                ):
                    continue

                if best_result is None or best["score"] > best_result["dimension_score"]:
                    best_result = {
                        "success": True,
                        "original": image,
                        "warped": warped,
                        "homography": H,
                        "inverse_homography": H_inv,
                        "corners": corners,
                        "rotation": k,
                        "dimensions": best["size"],
                        "grid": best["grid"],
                        "found": best["found"],
                        "not_found": best["not_found"],
                        "corrections": best.get("corrections", []),
                        "confidence": confidence,
                        "dimension_score": best["score"],
                        "all_dimension_results": all_results
                    }

                # Strong reading: stop searching.
                if best["word_coverage"] >= 0.70 and confidence >= 0.83:
                    self.last_rotation = k
                    return best_result

        if best_result is None:
            return {"success": False, "reason": "No grid found"}

        self.last_rotation = best_result["rotation"]
        return best_result
