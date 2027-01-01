"""Vergleicht docs/orchestra.js mit orchestra.py (braucht Node.js, kein Modell)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import orchestra

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js fehlt")

# Liest Fälle von stdin und spielt den Detektor nach: Er findet jede Person, die in
# den Ausschnitt ragt, und schneidet ihre Box am Rand ab.
RUNNER = """
const O = require(process.argv[1]);
const cases = JSON.parse(require('fs').readFileSync(0));
(async () => {
    const results = [];
    for (const { width, height, people, confidence } of cases) {
        const predict = async ([x1, y1, x2, y2]) => people
            .map(([a, b, c, d, score]) => ({ box: [
                Math.max(a, x1) - x1, Math.max(b, y1) - y1,
                Math.min(c, x2) - x1, Math.min(d, y2) - y1], score }))
            .filter(({ box }) => box[2] - box[0] > 5 && box[3] - box[1] > 5);
        const found = await O.detectPeople(width, height, predict, 0.05);
        const { stage, audience } = O.splitStage(found, width, height, confidence);
        results.push({ stage: stage.map(d => d.box), audience: audience.map(d => d.box) });
    }
    console.log(JSON.stringify(results));
})();
"""


def crowd(seed):
    """Zufälliges Orchester in der Mitte, Publikum dahinter und davor."""
    rng = np.random.default_rng(seed)
    width, height = [(2016, 1512), (4032, 3024), (1000, 700)][seed % 3]
    size = height / rng.uniform(9, 16)
    people = []
    for row in np.arange(0.05, 0.95, 0.7 * size / height):
        gap = 0.28 < row < 0.36 or 0.78 < row < 0.84
        for x in np.arange(0.05, 0.95, 0.6 * size / width):
            if rng.random() < (0.97 if gap else 0.25):
                continue
            h = size * rng.uniform(0.6, 1.2)
            cx = x * width + rng.normal(0, 0.1 * size)
            y = row * height + rng.normal(0, 0.1 * size)
            box = [cx - 0.22 * h, y, cx + 0.22 * h, y + h]
            box = [*np.clip(box[:2], 0, None), min(box[2], width), min(box[3], height)]
            people.append([*map(float, box), float(rng.uniform(0.05, 0.95))])
    return {"width": width, "height": height, "people": people, "confidence": 0.15}


def count_in_python(case):
    people = np.array(case["people"])

    def predict(crops, _size):
        results = []
        for crop in crops:
            # Das Testbild trägt in jedem Pixel seine eigenen Koordinaten
            x1, y1 = crop[0, 0]
            x2, y2 = crop[-1, -1] + 1
            boxes = np.column_stack(
                [
                    np.maximum(people[:, 0], x1) - x1,
                    np.maximum(people[:, 1], y1) - y1,
                    np.minimum(people[:, 2], x2) - x1,
                    np.minimum(people[:, 3], y2) - y1,
                ]
            )
            visible = (boxes[:, 2] - boxes[:, 0] > 5) & (boxes[:, 3] - boxes[:, 1] > 5)
            results.append((boxes[visible], people[visible, 4]))
        return results

    rows, columns = np.mgrid[0:case["height"], 0:case["width"]]
    image = np.stack([columns, rows], axis=2)
    boxes, _, on_stage = orchestra.count_orchestra(image, predict, case["confidence"])
    return boxes[on_stage], boxes[~on_stage]


def test_browser_version_gives_same_result():
    cases = [crowd(seed) for seed in range(12)]
    output = subprocess.run(
        ["node", "-e", RUNNER, str(ROOT / "docs" / "orchestra.js")],
        input=json.dumps(cases), capture_output=True, text=True, check=True,
    ).stdout
    for case, result in zip(cases, json.loads(output)):
        stage, audience = count_in_python(case)
        assert len(stage) > 20 and len(audience) > 5
        for expected, actual in ((stage, result["stage"]), (audience, result["audience"])):
            assert len(expected) == len(actual)
            np.testing.assert_allclose(
                np.array(sorted(expected.tolist())), np.array(sorted(actual)), atol=1e-6
            )
