"""
Zählverfahren für Orchesterfotos
================================
Reine NumPy-Bausteine, unabhängig vom verwendeten Detektor. Ablauf:

1. Ein schneller Durchlauf über das ganze Bild schätzt, wie groß die Personen sind.
2. Daraus ergeben sich Kachelgröße und Überlappung. Die Kacheln werden hochskaliert,
   damit Musiker für den Detektor so groß erscheinen wie Menschen auf normalen Fotos.
3. An Kachelkanten abgeschnittene Boxen werden verworfen, die Nachbarkachel sieht
   dieselbe Person vollständig.
4. Dubletten werden am Kopf erkannt statt am ganzen Körper: Dicht sitzende Musiker
   überlappen sich stark, haben aber verschiedene Köpfe.
5. Bühne und Publikum werden über die Lücke zwischen ihnen getrennt.

Diese Datei liegt identisch auch in ``huggingface/``, weil der Space nur diesen
Ordner enthält (``tests/test_orchestra.py`` prüft, dass beide gleich sind).
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# Kachelbreite und Überlappung in geschätzten Personenhöhen. Die Überlappung muss
# größer als eine Person sein, sonst wird jemand in jeder Kachel abgeschnitten.
TILE_HEIGHTS = 3.4
OVERLAP_HEIGHTS = 1.15
MIN_TILE = 256

# Eingabegröße des Detektors für den ersten Durchlauf und für die Kacheln
OVERVIEW_SIZE = 1920
TILE_INPUT_SIZE = 1024

# Ab dieser Überlappung (IoU) der Kopfregion gelten zwei Boxen als dieselbe Person
HEAD_IOU = 0.45
BODY_IOU = 0.8

# Zwei Personen gehören zur selben Gruppe, wenn ihre Köpfe höchstens so viele
# Personenhöhen auseinanderliegen
GROUP_DISTANCE = 1.15
# ... und Gruppen verschmelzen erst ab so vielen Kontakten pro Person
GROUP_CONTACT = 0.2
# Wer allein oder zu zweit steht (Schlagwerk, Solisten), gehört bis zu dieser Entfernung
# in Personenhöhen zur Bühne, sofern das Publikum weiter weg ist
LONER_DISTANCE = 2.0
LONER_GROUP = 2

# Für die Gruppenbildung zählen auch schwache Detektionen, sonst reißt die Bühne
# an Stellen auseinander, an denen ein Musiker nur unsicher erkannt wurde
GROUPING_CONFIDENCE = 0.1

# predict(liste_von_bildern, eingabegroesse) -> [(boxen Nx4 xyxy, konfidenzen N), ...]
Predictor = Callable[[List[np.ndarray], int], List[Tuple[np.ndarray, np.ndarray]]]


def _as_arrays(boxes, scores) -> Tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(scores, dtype=float).reshape(-1),
    )


def estimate_person_height(boxes, scores, min_confidence: float = 0.25) -> Optional[float]:
    """
    Schätzt die Höhe einer vollständig sichtbaren Person in Pixeln.

    Nimmt das 85%-Quantil, weil viele Boxen nur den sichtbaren Oberkörper umfassen.
    Gibt None zurück, wenn nichts erkannt wurde.
    """
    boxes, scores = _as_arrays(boxes, scores)
    boxes = boxes[scores >= min_confidence]
    if len(boxes) == 0:
        return None
    return float(np.percentile(boxes[:, 3] - boxes[:, 1], 85))


def tile_grid(
    width: int, height: int, tile: int, overlap: int
) -> List[Tuple[int, int, int, int]]:
    """Gleichmäßig verteilte Kacheln (x1, y1, x2, y2) mit mindestens ``overlap`` Überlappung."""

    def starts(length: int) -> List[int]:
        if length <= tile:
            return [0]
        count = int(np.ceil((length - tile) / max(1, tile - overlap))) + 1
        return [round(i * (length - tile) / (count - 1)) for i in range(count)]

    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in starts(height)
        for x in starts(width)
    ]


def drop_cut_boxes(boxes, scores, tile, width: int, height: int, margin: float = 6):
    """Verwirft Boxen (in Bildkoordinaten), die an einer inneren Kachelkante enden."""
    boxes, scores = _as_arrays(boxes, scores)
    x1, y1, x2, y2 = tile
    cut = (
        ((boxes[:, 0] < x1 + margin) & (x1 > 0))
        | ((boxes[:, 1] < y1 + margin) & (y1 > 0))
        | ((boxes[:, 2] > x2 - margin) & (x2 < width))
        | ((boxes[:, 3] > y2 - margin) & (y2 < height))
    )
    return boxes[~cut], scores[~cut]


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    top_left = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    return inter / np.maximum(area[:, None] + area[None] - inter, 1e-9)


def head_regions(boxes: np.ndarray) -> np.ndarray:
    """Oberer, quadratischer Teil jeder Box (Kopf und Schultern)."""
    heads = boxes.copy()
    size = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    heads[:, 3] = heads[:, 1] + size
    return heads


def head_nms(boxes, scores, head_iou: float = HEAD_IOU, body_iou: float = BODY_IOU):
    """
    Entfernt Dubletten anhand der Kopfregion, die sicherste Box bleibt.

    Zwei Boxen derselben Person haben denselben Kopf, aber oft verschiedene
    Unterkanten (Pult, Instrument). Bei hintereinander sitzenden Musikern ist es
    umgekehrt. Eine NMS über ganze Boxen verwechselt beide Fälle.
    """
    boxes, scores = _as_arrays(boxes, scores)
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    if len(boxes) < 2:
        return boxes, scores
    duplicate = (_iou_matrix(head_regions(boxes)) > head_iou) | (
        _iou_matrix(boxes) > body_iou
    )
    keep: List[int] = []
    for i in range(len(boxes)):
        if not duplicate[i, keep].any():
            keep.append(i)
    return boxes[keep], scores[keep]


def _components(linked: np.ndarray) -> np.ndarray:
    """Zusammenhangskomponenten eines Graphen (symmetrische boolesche Matrix)."""
    labels = np.full(len(linked), -1)
    for start in range(len(linked)):
        if labels[start] >= 0:
            continue
        labels[start] = start
        stack = [start]
        while stack:
            neighbours = np.flatnonzero(linked[stack.pop()] & (labels < 0))
            labels[neighbours] = start
            stack.extend(neighbours.tolist())
    return labels


def find_stage_group(
    boxes,
    width: int,
    height: int,
    max_distance: float = GROUP_DISTANCE,
    min_contact: float = GROUP_CONTACT,
) -> np.ndarray:
    """
    Bestimmt, welche Personen zur Gruppe auf der Bühne gehören (boolesche Maske).

    Personen sind benachbart, wenn ihre Köpfe höchstens ``max_distance``
    Personenhöhen auseinanderliegen. Brüstung oder Gang trennen das Publikum ab.

    Steht jemand in dieser Lücke, entsteht eine einzelne Brücke ins Publikum.
    Deshalb werden zuerst nur Nachbarn mit gemeinsamem Nachbarn verbunden. Danach
    kommen Gruppen zur Bühne hinzu, die genug Kontakte zu ihr haben: mindestens
    ``min_contact`` pro Person. Einzelne Musiker am Rand schaffen das, ein ganzer
    Publikumsblock nicht. Zuletzt wird zugeordnet, wer allein oder zu zweit etwas
    abseits steht: zur Bühne, wenn sie näher ist als das Publikum.

    Als Bühne gilt die Gruppe mit dem größten Gewicht nahe der Bildmitte.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)

    x = (boxes[:, 0] + boxes[:, 2]) / 2
    y = boxes[:, 1]
    size = boxes[:, 3] - boxes[:, 1]
    median = np.median(size)
    size = np.clip(size, 0.6 * median, 1.6 * median)
    distance = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    distance /= (size[:, None] + size[None]) / 2
    linked = distance < max_distance

    # Die Diagonale ist gesetzt: Verbundene Paare zählen sich selbst zweimal mit
    common = linked.astype(int) @ linked.astype(int)
    labels = _components(linked & (common > 2))

    weight = np.exp(
        -(((x / width - 0.5) / 0.3) ** 2 + ((y / height - 0.6) / 0.2) ** 2)
    )
    groups = np.unique(labels)
    stage = labels == max(groups, key=lambda label: weight[labels == label].sum())

    changed = True
    while changed:
        changed = False
        for label in groups:
            group = labels == label
            if stage[group].any():
                continue
            contacts = linked[np.ix_(group, stage)].sum()
            if contacts > 0 and contacts >= min_contact * group.sum():
                stage |= group
                changed = True

    rest = _components(linked & ~stage[:, None] & ~stage)
    small = np.array([(rest == label).sum() <= LONER_GROUP for label in rest])
    audience = ~stage & ~small
    result = stage.copy()
    for label in np.unique(rest[~stage & small]):
        group = rest == label
        to_stage = distance[np.ix_(group, stage)].min()
        to_audience = distance[np.ix_(group, audience)].min(initial=np.inf)
        if to_stage < min(LONER_DISTANCE, to_audience):
            result |= group
    return result


def detect_people(
    image: np.ndarray, predict: Predictor, confidence: float, batch: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Findet alle Personen auf einem Foto mit größenangepassten Kacheln.

    Args:
        image: Bild als Array (H, W, 3)
        predict: Detektor, siehe ``Predictor``
        confidence: Mindest-Konfidenz
        batch: Kacheln pro Detektoraufruf

    Returns:
        (Boxen Nx4 in Bildkoordinaten, Konfidenzen N)
    """
    height, width = image.shape[:2]
    overview = _as_arrays(*predict([image], OVERVIEW_SIZE)[0])
    # Ohne Anhaltspunkt: Personen von etwa 1/12 der Bildhöhe annehmen
    person = estimate_person_height(*overview) or height / 12

    tile = max(MIN_TILE, round(TILE_HEIGHTS * person))
    found = [(overview[0][overview[1] >= confidence], overview[1][overview[1] >= confidence])]
    if tile < max(width, height):
        overlap = round(tile * OVERLAP_HEIGHTS / TILE_HEIGHTS)
        tiles = tile_grid(width, height, tile, overlap)
        found = []
        for start in range(0, len(tiles), batch):
            part: Sequence = tiles[start:start + batch]
            crops = [image[y1:y2, x1:x2] for x1, y1, x2, y2 in part]
            for box, (boxes, scores) in zip(part, predict(crops, TILE_INPUT_SIZE)):
                boxes, scores = _as_arrays(boxes, scores)
                boxes = boxes + np.array([box[0], box[1], box[0], box[1]], dtype=float)
                boxes, scores = boxes[scores >= confidence], scores[scores >= confidence]
                found.append(drop_cut_boxes(boxes, scores, box, width, height))

    return head_nms(
        np.concatenate([b for b, _ in found]), np.concatenate([s for _, s in found])
    )


def count_orchestra(
    image: np.ndarray,
    predict: Predictor,
    confidence: float,
    max_distance: float = GROUP_DISTANCE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vollständiges Verfahren: Personen finden und der Bühne zuordnen.

    Returns:
        (Boxen Nx4, Konfidenzen N, boolesche Maske "auf der Bühne" N)
    """
    boxes, scores = detect_people(image, predict, min(confidence, GROUPING_CONFIDENCE))
    height, width = image.shape[:2]
    on_stage = find_stage_group(boxes, width, height, max_distance)
    sure = scores >= confidence
    return boxes[sure], scores[sure], on_stage[sure]
