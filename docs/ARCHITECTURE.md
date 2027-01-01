# Architecture

## Overview

Four front ends share one counting method:

```
CLI / Python API   REST API          HF Space             Web page
person_counter.py  api_server.py     huggingface/app.py   docs/app.js
        │               │                   │                  │
        └───────┬───────┘                   │            docs/detector.js
                │                           │            docs/worker.js (ONNX)
                ▼                           ▼                  ▼
          orchestra.py   ══ copy ══  huggingface/      docs/orchestra.js
                                     orchestra.py      (JavaScript port)
```

The method knows nothing about YOLO. It receives a function
`predict(images, input_size) -> [(boxes, scores), ...]` and only does geometry, so it
can be tested without a model.

Two duplicates are deliberate: the Space only contains the `huggingface/` folder, and the
web page needs JavaScript. `tests/test_orchestra.py` checks that the Python copies are
identical, `tests/test_web.py` checks that the port returns the same results.

## Counting method (`orchestra.py`)

| Step | Function | Purpose |
|------|----------|---------|
| 1 | `estimate_person_height` | One pass over the whole photo at 1920 px. The 85th percentile of the box heights is the height of a fully visible person. |
| 2 | `tile_grid` | Tiles of 3.4 person heights, overlapping by 1.15, each scaled to 1024 px. A person is then about 300 px tall, whatever the photo looks like. |
| 3 | `drop_cut_boxes` | Discards boxes that end at an inner tile edge. The overlap guarantees that a neighbouring tile shows the whole person. |
| 4 | `head_nms` | Merges duplicates by comparing head regions. |
| 5 | `find_stage_group` | Separates stage and audience. |

### Why compare heads?

Musicians sitting behind each other overlap by more than half, but their heads do not.
Two detections of one person share the head, but often differ at the lower edge (music
stand, instrument). Ordinary NMS on whole boxes gets both cases wrong.

### How stage and audience are separated

1. People are neighbours if their heads are at most 1.15 person heights apart.
2. Neighbours are connected only if they share another neighbour. A single person standing
   in the gap therefore does not connect stage and audience.
3. The stage is the group with the most weight near the image centre.
4. Further groups join if they have enough contacts to the stage (0.2 per person).
5. One or two people standing apart (percussion, soloists) join if the stage is within
   2 person heights and nearer than the audience.

Grouping also uses weak detections (confidence 0.1 and up), otherwise the stage falls apart
where a musician was detected with low confidence. They are not counted.

Limits: people on stage who are far from the ensemble are assigned to the audience, and the
method assumes that the stage is roughly in the centre of the photo.

## Strategies of `PersonCounter`

| Strategy | Description |
|----------|-------------|
| `orchestra` (default) | The method above |
| `full` | One YOLO pass over the whole image at 640 px, for small groups |
| `sahi` | Fixed tiles via the SAHI library, kept for comparison |

### Result

```python
{
    "image_path": "/path/to/image.jpg",
    "person_count": 42,                          # counted people
    "confidences": [0.95, 0.87, ...],
    "bounding_boxes": [[x1, y1, x2, y2], ...],
    "stage_count": 42,                           # None unless strategy is "orchestra"
    "audience_count": 130,
    "audience_boxes": [[x1, y1, x2, y2], ...],   # empty with stage_only=False
    "output_path": "/path/to/image_counted.jpg", # if save_output=True
    "strategy": "orchestra",
    "used_sahi": False,
}
```

In a directory run, images that fail have an `error` entry instead.

## REST API (`api_server.py`)

`POST /api/detect` takes an image as `image` and these parameters: `model`, `confidence`,
`strategy`, `stage_only`, `stage_distance`, `annotate`, `slice_size`, `slice_overlap`.

## Web page (`docs/`)

- `app.js`: user interface
- `orchestra.js`: port of the counting method
- `detector.js`: loads the model and distributes image sections to workers
- `worker.js`: runs YOLO with ONNX Runtime Web

With WebGPU there is one worker. Without it, several workers run in parallel, because
GitHub Pages does not send the headers that multithreaded WebAssembly needs.

All detections from 5 % confidence are kept. Moving the slider or switching between stage
and everyone only filters them again and does not run the model.

The models in `docs/models/` are created by `export_web_models.py`.

## Tests

| File | Needs |
|------|-------|
| `tests/test_orchestra.py` | NumPy |
| `tests/test_web.py` | Node.js, skipped without it |
| `tests/test_person_counter_mock.py` | ultralytics, flask, no weights |
| `tests/test_person_counter.py` | downloads YOLO weights |
