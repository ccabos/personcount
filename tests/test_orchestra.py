"""Tests für das Zählverfahren in orchestra.py (ohne YOLO-Modell)."""

from pathlib import Path

import numpy as np
import pytest

import orchestra

ROOT = Path(__file__).resolve().parent.parent


def person(x, y, h=100, w=45):
    """Box einer Person mit Kopfmitte x und Oberkante y."""
    return [x - w / 2, y, x + w / 2, y + h]


class TestTiles:
    @pytest.mark.parametrize("size", [(2016, 1512), (4032, 3024), (900, 700), (400, 300)])
    def test_every_person_fits_completely_into_some_tile(self, size):
        width, height = size
        tile, overlap = 448, 152
        tiles = orchestra.tile_grid(width, height, tile, overlap)
        for x in range(0, width - 50, 37):
            for y in range(0, height - 130, 41):
                box = np.array([[x, y, x + 50, y + 130]], dtype=float)
                assert any(
                    t[0] <= x and t[1] <= y and t[2] >= x + 50 and t[3] >= y + 130
                    and len(orchestra.drop_cut_boxes(box, [1.0], t, width, height)[0])
                    for t in tiles
                ), (x, y)

    def test_small_image_is_one_tile(self):
        assert orchestra.tile_grid(300, 200, 448, 150) == [(0, 0, 300, 200)]

    def test_box_at_image_border_is_kept(self):
        box = [[0, 0, 40, 100]]
        kept, _ = orchestra.drop_cut_boxes(box, [0.9], (0, 0, 448, 448), 2000, 1500)
        assert len(kept) == 1

    def test_box_at_inner_edge_is_dropped(self):
        box = [[410, 100, 447, 200]]
        kept, _ = orchestra.drop_cut_boxes(box, [0.9], (0, 0, 448, 448), 2000, 1500)
        assert len(kept) == 0


class TestHeadNms:
    def test_same_head_different_lower_edge_is_one_person(self):
        boxes = [[100, 100, 145, 220], [100, 100, 145, 155]]
        kept, scores = orchestra.head_nms(boxes, [0.8, 0.6])
        assert len(kept) == 1
        assert scores[0] == 0.8

    def test_overlapping_musicians_with_different_heads_are_two(self):
        # Körper überlappen mit IoU > 0.55, die Köpfe liegen 30 px auseinander
        boxes = [[100, 100, 145, 240], [103, 130, 148, 240]]
        kept, _ = orchestra.head_nms(boxes, [0.8, 0.7])
        assert len(kept) == 2

    def test_empty(self):
        kept, scores = orchestra.head_nms([], [])
        assert kept.shape == (0, 4) and len(scores) == 0


class TestStageGroup:
    def stage(self):
        return [person(700 + 80 * c, 650 + 70 * r) for r in range(4) for c in range(8)]

    def audience(self):
        return [person(600 + 50 * c, 250 + 60 * r) for r in range(4) for c in range(16)]

    def test_separates_stage_and_audience(self):
        stage, audience = self.stage(), self.audience()
        mask = orchestra.find_stage_group(stage + audience, 2000, 1500)
        assert mask[:len(stage)].all()
        assert not mask[len(stage):].any()

    def test_single_bridge_person_does_not_pull_in_the_audience(self):
        stage, audience = self.stage(), self.audience()
        bridge = [person(780, 540)]  # steht genau in der Lücke
        mask = orchestra.find_stage_group(stage + audience + bridge, 2000, 1500)
        assert mask[:len(stage)].all()
        assert not mask[len(stage):len(stage) + len(audience)].any()

    def test_lone_musician_at_the_edge_belongs_to_the_stage(self):
        stage = self.stage()
        mask = orchestra.find_stage_group(stage + [person(600, 650)], 2000, 1500)
        assert mask.all()

    def test_soloist_standing_apart_belongs_to_the_nearer_side(self):
        stage, audience = self.stage(), self.audience()
        soloists = [person(530, 750), person(1420, 750), person(1420, 790)]
        usher = [person(1400, 535)]  # näher am Publikum als an der Bühne
        mask = orchestra.find_stage_group(stage + soloists + audience + usher, 2000, 1500)
        assert mask[:len(stage) + len(soloists)].all()
        assert not mask[len(stage) + len(soloists):].any()

    def test_row_of_people_apart_from_the_stage_is_not_counted(self):
        stage = self.stage()
        row = [person(1430, 650 + 70 * r) for r in range(4)]
        mask = orchestra.find_stage_group(stage + row, 2000, 1500)
        assert mask[:len(stage)].all()
        assert not mask[len(stage):].any()

    def test_empty(self):
        assert len(orchestra.find_stage_group([], 2000, 1500)) == 0


class FakeDetector:
    """Liefert bekannte Personen, aber nur, wenn sie groß genug abgebildet sind."""

    def __init__(self, people, min_pixels=0):
        self.people = np.array(people, dtype=float)
        self.min_pixels = min_pixels
        self.calls = []

    def __call__(self, images, size):
        self.calls.append((len(images), size))
        out = []
        for image in images:
            # Die Pixel enthalten ihre eigenen Koordinaten, daraus folgt der Versatz
            x0, y0 = image[0, 0, 0], image[0, 0, 1]
            h, w = image.shape[:2]
            b = self.people - np.array([x0, y0, x0, y0])
            visible = (b[:, 2] > 5) & (b[:, 3] > 5) & (b[:, 0] < w - 5) & (b[:, 1] < h - 5)
            b = np.clip(b[visible], 0, [w, h, w, h])
            b = b[(b[:, 3] - b[:, 1]) * size / max(w, h) >= self.min_pixels]
            out.append((b, np.full(len(b), 0.7)))
        return out


def coordinate_image(width, height):
    image = np.zeros((height, width, 3), dtype=np.int32)
    image[..., 0] = np.arange(width)[None]
    image[..., 1] = np.arange(height)[:, None]
    return image


class TestCountOrchestra:
    def test_counts_each_person_once_across_tiles(self):
        people = [person(300 + 75 * c, 500 + 65 * r) for r in range(7) for c in range(18)]
        boxes, scores, on_stage = orchestra.count_orchestra(
            coordinate_image(2000, 1500), FakeDetector(people), 0.15
        )
        assert len(boxes) == len(people)
        assert on_stage.all()

    def test_finds_people_too_small_for_the_full_image(self):
        # Nur eine nahe Person ist im Ganzbild groß genug, in den Kacheln alle
        people = [person(300 + 75 * c, 500 + 65 * r) for r in range(7) for c in range(18)]
        people[0] = person(300, 480, h=120)
        detector = FakeDetector(people, min_pixels=110)
        assert len(detector([coordinate_image(2000, 1500)], 1920)[0][0]) == 1
        boxes, _, _ = orchestra.count_orchestra(
            coordinate_image(2000, 1500), detector, 0.15
        )
        assert len(boxes) == len(people)

    def test_empty_photo(self):
        boxes, scores, on_stage = orchestra.count_orchestra(
            coordinate_image(800, 600), FakeDetector(np.zeros((0, 4))), 0.15
        )
        assert len(boxes) == len(scores) == len(on_stage) == 0

    def test_confidence_filters_after_grouping(self):
        people = [person(800 + 80 * c, 700) for c in range(5)]

        def predict(images, size):
            return [
                (b, np.where(np.arange(len(b)) % 2, 0.12, 0.7))
                for b, _ in FakeDetector(people)(images, size)
            ]

        image = coordinate_image(1000, 900)
        assert len(orchestra.count_orchestra(image, predict, 0.1)[0]) >= \
            len(orchestra.count_orchestra(image, predict, 0.5)[0])


def test_huggingface_copy_is_identical():
    original = (ROOT / "orchestra.py").read_text(encoding="utf-8")
    copy = (ROOT / "huggingface" / "orchestra.py").read_text(encoding="utf-8")
    assert original == copy, "Bitte orchestra.py nach huggingface/ kopieren"
