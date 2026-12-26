
import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.io.video_source import VideoSource
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.grid.rectifier import rectify_grid
from ar_wordsearch.ar.renderer import draw_matches_on_original
from ar_wordsearch.tracking import (
    LKTracker,
    TrackingFSM,
    CornerSmoother,
    assess_occlusion,
    calculate_blur_score,
)


# BGR colors, one per found word.
COLORS = [
    (0, 200, 0), (255, 100, 0), (0, 140, 255), (200, 0, 200),
    (200, 200, 0), (0, 215, 255), (130, 0, 75), (0, 128, 128),
    (147, 20, 255), (50, 205, 154),
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Real-Time AR Word Search Solver"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="camera index (e.g. 0), 'camera', 'video', 'images' "
             "or a video file / image folder path"
    )
    parser.add_argument("--mirror", action="store_true",
                        help="un-mirror a webcam that flips the image")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--path", type=str, default=None)
    parser.add_argument("--words", type=str, default="data/words.txt")
    parser.add_argument("--output", type=str, default="results/demo")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)

    args = parser.parse_args()

    args.camera_index = 0
    if args.source.isdigit():
        args.camera_index = int(args.source)
        args.source = "camera"
    elif args.source not in ("camera", "video", "images"):
        if Path(args.source).is_dir():
            args.source, args.path = "images", args.source
        elif Path(args.source).is_file():
            args.source, args.path = "video", args.source
        else:
            parser.error(f"Unknown source: {args.source}")

    if args.source in ("video", "images") and not args.path:
        parser.error("--path is required for video and images sources")

    if args.source == "video" and not Path(args.path).is_file():
        parser.error(f"Video file does not exist: {args.path}")

    if args.source == "images" and not Path(args.path).is_dir():
        parser.error(f"Image directory does not exist: {args.path}")

    if not Path(args.words).is_file():
        parser.error(f"Words file does not exist: {args.words}")

    return args



def draw_result(frame, result, fps=None, state="SEARCH"):
    output = frame.copy()

    if result is not None and result.get("success", False):
        dimensions = result["dimensions"]
        found = result["found"]
        inverse_homography = result.get("inverse_homography")

        # Draw each word in its own color.
        if inverse_homography is not None:
            for index, match in enumerate(found):
                output = draw_matches_on_original(
                    original_image=output,
                    matches=[match],
                    rows=dimensions,
                    cols=dimensions,
                    inverse_homography=inverse_homography,
                    warped_size=(800, 800),
                    color=COLORS[index % len(COLORS)],
                    thickness=4,
                    show_labels=True,
                    corrections=result.get("corrections", []),
                )

        # Draw the detected grid boundary on the original frame.
        corners = result.get("corners")

        if corners is not None:
            corners = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)

            cv2.polylines(
                output,
                [corners],
                isClosed=True,
                color=(255, 180, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        found_count = len(found)
        total_words = found_count + len(result["not_found"])

        info = [
            f"Grid: {dimensions}x{dimensions}",
            f"Words: {found_count}/{total_words}",
            f"OCR confidence: {result['confidence']:.2%}",
            f"State: {state}",
        ]

    else:
        info = [
            "Grid detection failed",
            f"State: {state}",
        ]

    if fps is not None:
        info.append(f"FPS: {fps:.2f}")

    bar_height = 195

    bar = np.zeros(
        (bar_height, output.shape[1], 3),
        dtype=np.uint8,
    )

    y = 28

    for line in info:
        cv2.putText(bar, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        y += 25

    words = []
    if result is not None and result.get("success", False):
        words = [
            (match.word, COLORS[i % len(COLORS)])
            for i, match in enumerate(result["found"])
        ] + [(f"X {word}", (0, 0, 255)) for word in result["not_found"]]

    x, y = 15, 160
    for text, color in words:
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
        if x + width > bar.shape[1] - 10:
            x, y = 15, y + 25
        cv2.putText(bar, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
        x += width + 18

    return np.vstack([bar, output])


def main():
    args = parse_arguments()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s")

    project_root = Path(__file__).resolve().parent.parent

    words_path = Path(args.words)
    if not words_path.is_absolute():
        words_path = project_root / words_path

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    source_argument = args.camera_index if args.source == "camera" else args.path

    print("Initializing Word Search Pipeline...")
    pipeline = WordSearchPipeline(words_path)

    tracker = LKTracker()
    fsm = TrackingFSM(lock_frames=3, lost_frames=5)
    smoother = CornerSmoother(alpha=0.65)

    print(f"\nInput source: {args.source}")

    video_source = VideoSource(
        source_argument,
        width=args.width,
        height=args.height
    )

    cv2.namedWindow("AR Word Search Solver", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AR Word Search Solver", 800, 800)

    frame_index = 0
    paused = False
    previous_result = None
    tracking_initialized = False
    processing_times = []

    try:
        while True:
            if paused:
                key = cv2.waitKey(0) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord("p"):
                    paused = False

                continue

            success, frame = video_source.read()

            if not success:
                print("Input source finished.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            frame_index += 1
            start_time = time.perf_counter()

            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Image-folder mode: each image is an independent input.
            if args.source == "images":
                result = pipeline.process_image(frame)
                state = "READ" if result["success"] else "SEARCH"

            else:
                result = None
                tracking_success = False

                # Try tracking only if a previous grid was initialized.
                if tracking_initialized:
                    tracking_result = tracker.update(gray)

                    if tracking_result["success"]:
                        blur_score = calculate_blur_score(gray)

                        occluded, reason = assess_occlusion(
                            tracking_result,
                            blur_score,
                            min_blur_score=10.0
                        )

                        if not occluded:
                            tracked_corners = smoother.update(
                                tracking_result["corners"]
                            )

                            try:
                                (
                                    warped,
                                    homography,
                                    inverse_homography,
                                    refined
                                ) = rectify_grid(
                                    gray,
                                    tracked_corners,
                                    output_size=800
                                )

                                # Reuse the previous OCR result.
                                result = previous_result.copy()
                                result["warped"] = warped
                                result["homography"] = homography
                                result["inverse_homography"] = inverse_homography
                                result["corners"] = refined

                                tracking_success = True

                                fsm.update(
                                    detected=True,
                                    recognized=True,
                                    tracked=True
                                )

                            except (ValueError, cv2.error) as exc:
                                print(
                                    f"Invalid tracked corners on frame "
                                    f"{frame_index}: {exc}"
                                )

                        else:
                            print(
                                f"Tracking rejected on frame {frame_index}: "
                                f"{reason}"
                            )

                # Full detection is always available as a fallback.
                if not tracking_success:
                    result = pipeline.process_image(frame)

                    if result["success"]:
                        corners = np.asarray(
                            result["corners"],
                            dtype=np.float32
                        )

                        corners = smoother.update(corners)

                        tracking_initialized = tracker.initialize(
                            gray,
                            corners
                        )

                        if not tracking_initialized:
                            print(
                                f"Warning: Could not initialize tracker "
                                f"on frame {frame_index}"
                            )

                        previous_result = result.copy()

                        fsm.update(
                            detected=True,
                            recognized=True
                        )

                    else:
                        tracking_initialized = False
                        previous_result = None
                        fsm.update(detected=False)

                state = fsm.state

            processing_time = time.perf_counter() - start_time

            fps = (
                1.0 / processing_time
                if processing_time > 0 else 0.0
            )

            processing_times.append(processing_time)

            output = draw_result(
                frame,
                result,
                fps,
                state
            )

            # Save every processed image in image-folder mode.
            if args.source == "images":
                save_path = output_dir / f"image_{frame_index:04d}.png"
                cv2.imwrite(str(save_path), output)

                print(
                    f"Processed image {frame_index}: "
                    f"{'success' if result['success'] else 'failed'}"
                )

            # Resize only for display.
            h, w = output.shape[:2]
            scale = min(800 / w, 800 / h)

            display_frame = cv2.resize(
                output,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow("AR Word Search Solver", display_frame)

            print(
                f"Frame {frame_index} | "
                f"State: {state} | "
                f"Processing: {processing_time * 1000:.1f} ms | "
                f"FPS: {fps:.2f}"
            )

            if args.source == "images":
                key = cv2.waitKey(0) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF

            if args.debug and result and result.get("success"):
                cv2.imshow("Rectified grid", result["warped"])

            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = True
            elif key == ord("r"):
                tracker.reset()
                fsm.reset()
                smoother.reset()
                pipeline.last_rotation = 0
                previous_result = None
                tracking_initialized = False
                print("Reset.")
            elif key == ord("s"):
                save_path = output_dir / f"snapshot_{frame_index:06d}.png"
                cv2.imwrite(str(save_path), output)
                print(f"Snapshot saved: {save_path}")

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        video_source.release()
        cv2.destroyAllWindows()

    print(f"\nProcessed frames: {frame_index}")

    if processing_times:
        median_time = float(np.median(processing_times))
        median_fps = 1.0 / median_time if median_time > 0 else 0.0

        print(f"Median processing time: {median_time * 1000:.2f} ms")
        print(f"Median processing FPS: {median_fps:.2f}")

    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
