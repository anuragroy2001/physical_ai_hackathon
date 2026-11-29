"""Local perception: SAM 3 finds the bin and the balls, geometry does the rest.

No language model looks at camera frames here. SAM 3 segments the bin and the balls
from text prompts, a frame difference picks out the ball that is new, and a table
calibration turns pixels into metres in the robot's frame.
"""

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from gap.perception import BinEstimate, GraspCheck, Landing, Verification

# A ball mask counts as new when at least this share of it changed between frames.
NEW_BALL_CHANGED_FRACTION = 0.35
# Grey-level change, out of 255, that counts as a changed pixel.
CHANGE_THRESHOLD = 28
# There is one bin, so take the best match even at a modest score: a ball inside it
# lowers its score.
BIN_SCORE_THRESHOLD = 0.3
# A crumpled tissue scores about 0.55 on real frames; the white gripper finger scores
# lower and is far larger than a ball.
BALL_SCORE_THRESHOLD = 0.4
BALL_MAX_IMAGE_SHARE = 0.02
# The share of the bin outline, measured from its centre, that counts as inside.
INSIDE_SHARE = 0.75


@dataclass(frozen=True)
class TableCalibration:
    """Maps scene-camera pixels to the table plane in the arm's frame.

    Table coordinates are metres from the shoulder pan axis: (forward, left). The
    mapping is a plane homography, so it is exact only for points on the table.
    """

    homography: np.ndarray
    image_size: tuple[int, int]

    @classmethod
    def from_points(
        cls,
        pixels: list[tuple[float, float]],
        table_points: list[tuple[float, float]],
        image_size: tuple[int, int],
    ) -> "TableCalibration":
        if len(pixels) != len(table_points) or len(pixels) < 4:
            raise ValueError("Calibration needs at least four pixel/table point pairs")
        homography, _ = cv2.findHomography(
            np.asarray(pixels, dtype=np.float64), np.asarray(table_points, dtype=np.float64)
        )
        if homography is None:
            raise ValueError("The calibration points do not define a plane mapping")
        return cls(homography, image_size)

    @classmethod
    def load(cls, path: Path) -> "TableCalibration":
        data = json.loads(path.read_text())
        return cls(np.asarray(data["homography"], dtype=np.float64), tuple(data["image_size"]))

    def save(self, path: Path, **extra: object) -> None:
        path.write_text(
            json.dumps(
                {
                    "homography": self.homography.tolist(),
                    "image_size": list(self.image_size),
                    **extra,
                },
                indent=2,
            )
        )

    def to_table(self, pixel: tuple[float, float], image_size: tuple[int, int]) -> tuple[float, float]:
        # A frame at another resolution is the same view scaled.
        u = pixel[0] * self.image_size[0] / image_size[0]
        v = pixel[1] * self.image_size[1] / image_size[1]
        x, y, w = self.homography @ np.array([u, v, 1.0])
        return float(x / w), float(y / w)

    def to_pixel(self, table_point: tuple[float, float]) -> tuple[float, float]:
        u, v, w = np.linalg.inv(self.homography) @ np.array([*table_point, 1.0])
        return float(u / w), float(v / w)


def polar(table_point: tuple[float, float]) -> tuple[float, float]:
    """Distance in metres and heading in degrees (positive left) from the pan axis."""
    forward, left = table_point
    return math.hypot(forward, left), math.degrees(math.atan2(left, forward))


@dataclass(frozen=True)
class Detection:
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def centroid(self) -> tuple[float, float]:
        rows, columns = np.nonzero(self.mask)
        if not len(rows):
            return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        return float(columns.mean()), float(rows.mean())

    @property
    def hull(self) -> np.ndarray:
        """The mask's convex outline: a bin with a ball in it has a hole in its mask."""
        rows, columns = np.nonzero(self.mask)
        points = np.stack([columns, rows], axis=1).astype(np.int32)
        return cv2.convexHull(points)

    def contains(self, pixel: tuple[float, float]) -> bool:
        """Whether a ball centred on this pixel is inside the bin.

        Tested against the outline shrunk toward its centre. Seen at a slant, a ball
        resting against the outside of the near wall overlaps the full outline; a ball
        inside sits nearer the middle, never closer to the wall than its own radius.
        """
        centre = np.array(self.hull_centre)
        inner = (centre + INSIDE_SHARE * (self.hull.reshape(-1, 2) - centre)).astype(np.float32)
        return cv2.pointPolygonTest(inner.reshape(-1, 1, 2), pixel, False) >= 0

    @property
    def hull_centre(self) -> tuple[float, float]:
        moments = cv2.moments(self.hull)
        if not moments["m00"]:
            return self.centroid
        return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


class Detector(Protocol):
    def detect(
        self, image: Image.Image, prompt: str, threshold: float | None = None
    ) -> list[Detection]: ...


class Sam3Detector:
    """Text-prompted segmentation with SAM 3 through Hugging Face Transformers."""

    def __init__(self, model_id: str = "facebook/sam3", threshold: float = 0.5) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self._torch = torch
        if torch.cuda.is_available():
            self._device = "cuda"
        elif torch.backends.mps.is_available():  # Apple Silicon GPU
            self._device = "mps"
        else:
            self._device = "cpu"
        # float16 only on CUDA; MPS keeps float32 to avoid half-precision op gaps.
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._threshold = threshold
        try:
            # Use the downloaded copy without asking the Hub, so it works offline.
            self._processor = Sam3Processor.from_pretrained(model_id, local_files_only=True)
            model = Sam3Model.from_pretrained(
                model_id, dtype=self._dtype, local_files_only=True
            )
        except OSError:
            self._processor = Sam3Processor.from_pretrained(model_id)
            model = Sam3Model.from_pretrained(model_id, dtype=self._dtype)
        self._model = model.to(self._device).eval()
        # WHY: the image encoder is nearly all of SAM 3's cost, and a look asks several
        # prompts of one frame (bins, then each item type). Encoding the frame once and
        # reusing it took a 4-prompt look from 37 s to 7 s on MPS, same detections. The
        # image itself is kept so an identity check cannot match a recycled id().
        self._encoded: tuple[Image.Image, object, list[list[int]]] | None = None
        self._text: dict[str, dict[str, object]] = {}

    def _vision(self, image: Image.Image) -> tuple[object, list[list[int]]]:
        if self._encoded is None or self._encoded[0] is not image:
            inputs = self._processor(images=image, return_tensors="pt").to(self._device)
            with self._torch.inference_mode():
                embeds = self._model.get_vision_features(
                    pixel_values=inputs["pixel_values"].to(self._dtype)
                )
            self._encoded = (image, embeds, inputs["original_sizes"].tolist())
        return self._encoded[1], self._encoded[2]

    def detect(
        self, image: Image.Image, prompt: str, threshold: float | None = None
    ) -> list[Detection]:
        torch = self._torch
        embeds, sizes = self._vision(image)
        if prompt not in self._text:
            text = self._processor(text=prompt, return_tensors="pt").to(self._device)
            self._text[prompt] = {k: text[k] for k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            outputs = self._model(vision_embeds=embeds, **self._text[prompt])
        result = self._processor.post_process_instance_segmentation(
            outputs,
            threshold=self._threshold if threshold is None else threshold,
            mask_threshold=0.5,
            target_sizes=sizes,
        )[0]
        masks = result["masks"].cpu().numpy().astype(bool)
        boxes = result["boxes"].float().cpu().numpy()
        scores = result["scores"].float().cpu().numpy()
        return [
            Detection(float(score), tuple(float(v) for v in box), mask)
            for score, box, mask in zip(scores, boxes, masks, strict=True)
            if mask.any()
        ]


def decode(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


def changed_pixels(before: Image.Image, after: Image.Image) -> np.ndarray:
    if before.size != after.size:
        before = before.resize(after.size)
    grey = [
        cv2.GaussianBlur(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), (5, 5), 0)
        for image in (before, after)
    ]
    return cv2.absdiff(grey[0], grey[1]) > CHANGE_THRESHOLD


class LocalPerception:
    """Judges camera frames with a segmentation model and table geometry."""

    # A fixed camera's frames line up, so changed pixels are evidence of a new ball.
    use_frame_difference = True

    def __init__(
        self,
        detector: Detector,
        calibration: TableCalibration,
        *,
        bin_prompt: str = "bin",
        ball_prompt: str = "tissue ball",
        debug_directory: Path | None = None,
    ) -> None:
        self._detector = detector
        self._calibration = calibration
        self._bin_prompt = bin_prompt
        self._ball_prompt = ball_prompt
        self.debug_directory = debug_directory
        self._overlays = 0
        self._last_bin: Detection | None = None

    async def plan_graph(
        self, instruction: str, catalog: str, feedback: str | None = None
    ) -> str | None:
        return None

    def _bin(self, image: Image.Image) -> Detection | None:
        found = self._detector.detect(image, self._bin_prompt, BIN_SCORE_THRESHOLD)
        return max(found, key=lambda detection: detection.score, default=None)

    def _balls(self, image: Image.Image) -> list[Detection]:
        found = self._detector.detect(image, self._ball_prompt, BALL_SCORE_THRESHOLD)
        largest = BALL_MAX_IMAGE_SHARE * image.width * image.height
        return [ball for ball in found if ball.area <= largest]

    def _bin_in_either(self, before: Image.Image, after: Image.Image) -> Detection | None:
        """The bin does not move during a throw, so prefer the earlier frame: a ball
        that lands against the bin can be segmented as part of it and stretch its
        outline. The outline is kept for the verification that follows."""
        self._last_bin = self._bin(before) or self._bin(after)
        return self._last_bin

    def _landed_in_bin(
        self, bin_found: Detection, before: Image.Image, balls: list[Detection]
    ) -> bool:
        """More balls inside the bin outline than before the throw: a ball that lands
        on top of an earlier one is not a new detection, but it is one more ball."""
        earlier = self._balls(before)
        inside_before = sum(bin_found.contains(ball.centroid) for ball in earlier)
        inside_after = sum(bin_found.contains(ball.centroid) for ball in balls)
        return inside_after > inside_before

    def _table(self, pixel: tuple[float, float], image: Image.Image) -> tuple[float, float]:
        return self._calibration.to_table(pixel, image.size)

    def _overlay(
        self,
        label: str,
        image: Image.Image,
        bin_found: Detection | None,
        balls: list[Detection],
        new_ball: tuple[float, float] | None,
        lines: list[str],
    ) -> None:
        if self.debug_directory is None:
            return
        canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if bin_found is not None:
            cv2.polylines(canvas, [bin_found.hull], True, (255, 160, 0), 2)
        for ball in balls:
            centre = tuple(round(v) for v in ball.centroid)
            cv2.circle(canvas, centre, 10, (200, 200, 200), 1)
        if new_ball is not None:
            cv2.circle(canvas, tuple(round(v) for v in new_ball), 14, (0, 220, 0), 3)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 10 + 24 * len(lines)), (0, 0, 0), -1)
        for row, text in enumerate(lines):
            origin = (10, 24 + 24 * row)
            cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        self._overlays += 1
        path = self.debug_directory / f"vision-{self._overlays:03d}-{label}.jpg"
        cv2.imwrite(str(path), canvas)

    async def locate_bin(self, image: bytes) -> BinEstimate:
        frame = decode(image)
        found = self._bin(frame)
        if found is None:
            self._overlay("locate", frame, None, [], None, [f"no '{self._bin_prompt}' found"])
            return BinEstimate(visible=False, note=f"SAM 3 found no '{self._bin_prompt}'")
        distance, heading = polar(self._table(found.hull_centre, frame))
        note = f"SAM 3 '{self._bin_prompt}' score {found.score:.2f}"
        self._overlay(
            "locate", frame, found, [], None, [f"bin {distance:.2f} m at {heading:+.0f} deg"]
        )
        return BinEstimate(
            visible=True, heading_degrees=heading, distance_m=distance, note=note
        )

    async def check_grasp(self, image: bytes) -> GraspCheck:
        frame = decode(image)
        balls = self._balls(frame)
        # A held ball fills a visible share of the wrist camera's view.
        share = max((ball.area for ball in balls), default=0) / (frame.width * frame.height)
        return GraspCheck(holding=share > 0.01, note=f"largest ball covers {share:.1%} of the view")

    def _new_ball(
        self, before: Image.Image, after: Image.Image, balls: list[Detection]
    ) -> tuple[tuple[float, float] | None, str]:
        """Pick the ball that was not there before the throw.

        Two independent signs: SAM 3 found no ball at that spot in the earlier frame,
        or most of the ball's pixels changed. Either is enough, because a white ball
        on a bright table barely changes the pixels under it, and a ball that lands
        against an old one sits where a ball already was.
        """
        earlier = [ball.centroid for ball in self._balls(before)]
        changed = changed_pixels(before, after)

        def reach(ball: Detection) -> float:
            diameter = max(2.0 * math.sqrt(ball.area / math.pi), 8.0)
            return diameter if self.use_frame_difference else 1.5 * diameter

        # Each earlier ball accounts for at most one ball now, so a ball that lands
        # beside an old one is still left over as new.
        left_over = list(range(len(balls)))
        for centre in earlier:
            nearest = min(
                left_over,
                key=lambda index: math.dist(balls[index].centroid, centre),
                default=None,
            )
            if nearest is not None and math.dist(balls[nearest].centroid, centre) <= reach(
                balls[nearest]
            ):
                left_over.remove(nearest)
        candidates = []
        for index, ball in enumerate(balls):
            unmatched = index in left_over
            share = float(changed[ball.mask].mean())
            moved = self.use_frame_difference and share >= NEW_BALL_CHANGED_FRACTION
            if unmatched or moved:
                candidates.append((unmatched, share * ball.score, share, ball))
        if candidates:
            unmatched, _, share, ball = max(candidates, key=lambda item: item[:2])
            evidence = "not in the earlier frame" if unmatched else "pixels changed"
            return (
                ball.centroid,
                f"new ball: SAM 3 score {ball.score:.2f}, {evidence}, {share:.0%} changed",
            )
        if not self.use_frame_difference:
            return None, f"no new '{self._ball_prompt}' among {len(balls)} detected"
        # No segmented ball is new. Fall back to the largest ball-sized changed blob.
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            changed.astype(np.uint8), connectivity=8
        )
        areas = [ball.area for ball in balls]
        low, high = (
            (0.3 * float(np.median(areas)), 3.0 * float(np.median(areas)))
            if areas
            else (30.0, 0.004 * changed.size)
        )
        blobs = [
            (int(stats[index, cv2.CC_STAT_AREA]), tuple(float(v) for v in centroids[index]))
            for index in range(1, count)
            if low <= stats[index, cv2.CC_STAT_AREA] <= high
        ]
        if not blobs:
            return None, "no new ball: SAM 3 found none and nothing ball-sized changed"
        _, centre = max(blobs)
        return centre, "new ball found by frame difference only"

    async def judge_landing(self, before: bytes, after: bytes) -> Landing:
        frame_before, frame_after = decode(before), decode(after)
        bin_found = self._bin_in_either(frame_before, frame_after)
        balls = self._balls(frame_after)
        if bin_found is None:
            note = f"SAM 3 found no '{self._bin_prompt}'"
            self._overlay("judge", frame_after, None, balls, None, [note])
            return Landing(verdict="unclear", note=note)
        new_ball, how = self._new_ball(frame_before, frame_after, balls)
        if new_ball is None and self._landed_in_bin(bin_found, frame_before, balls):
            self._overlay("judge", frame_after, bin_found, balls, None, ["in the bin"])
            return Landing(
                verdict="in",
                range_error_cm=0.0,
                lateral_error_cm=0.0,
                note="one more ball inside the bin outline than before the throw",
            )
        if new_ball is None:
            self._overlay("judge", frame_after, bin_found, balls, None, [how])
            return Landing(verdict="unclear", note=how)
        bin_distance, bin_heading = polar(self._table(bin_found.hull_centre, frame_after))
        if bin_found.contains(new_ball):
            self._overlay("judge", frame_after, bin_found, balls, new_ball, ["in the bin", how])
            return Landing(
                verdict="in",
                range_error_cm=0.0,
                lateral_error_cm=0.0,
                bin_distance_m=bin_distance,
                note=f"{how}; inside the bin outline",
            )
        ball_distance, ball_heading = polar(self._table(new_ball, frame_after))
        range_error = ball_distance - bin_distance
        lateral_error = bin_distance * math.sin(math.radians(ball_heading - bin_heading))
        if abs(range_error) >= abs(lateral_error):
            verdict = "short" if range_error < 0 else "long"
        else:
            verdict = "left" if lateral_error > 0 else "right"
        summary = (
            f"{verdict}: range {range_error * 100:+.0f} cm, lateral {lateral_error * 100:+.0f} cm"
        )
        self._overlay("judge", frame_after, bin_found, balls, new_ball, [summary, how])
        return Landing(
            verdict=verdict,
            range_error_cm=range_error * 100,
            lateral_error_cm=lateral_error * 100,
            landing_distance_m=ball_distance,
            bin_distance_m=bin_distance,
            note=f"{how}; landed {ball_distance:.2f} m out, bin at {bin_distance:.2f} m",
        )

    async def verify_in_bin(self, image: bytes) -> Verification:
        frame = decode(image)
        bin_found = self._last_bin or self._bin(frame)
        balls = self._balls(frame)
        if bin_found is None:
            note = f"SAM 3 found no '{self._bin_prompt}'"
            self._overlay("verify", frame, None, balls, None, [note])
            return Verification(ball_in_bin=False, note=note)
        inside = [ball for ball in balls if bin_found.contains(ball.centroid)]
        note = f"{len(inside)} of {len(balls)} detected balls are inside the bin outline"
        marker = inside[0].centroid if inside else None
        self._overlay("verify", frame, bin_found, balls, marker, [note])
        return Verification(ball_in_bin=bool(inside), note=note)
