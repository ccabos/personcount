"""
Orchester-Personenzähler - Hugging Face Spaces Edition

Verfahren:
  - Orchester (Standard): größenangepasste Kacheln, Trennung von Bühne und
    Publikum, siehe orchestra.py
  - Ganzbild: eine YOLO-Inferenz über das ganze Bild, schnell, aber nur für
    kleine Gruppen geeignet
"""

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

import orchestra

MODELS = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"]
DEFAULT_MODEL = "yolo26s.pt"

ORCHESTRA = "Orchester (nur Bühne)"
EVERYONE = "Orchester (alle Personen)"
FULL = "Ganzbild (schnell, kleine Gruppen)"

yolo_models = {}


def get_yolo(model_name):
    """Load and cache a YOLO model."""
    if model_name not in yolo_models:
        print(f"Loading YOLO model: {model_name}")
        yolo_models[model_name] = YOLO(model_name)
    return yolo_models[model_name]


def make_predictor(model, confidence):
    """Adapt a YOLO model to the interface expected by orchestra.py."""
    def predict(images, size):
        results = model(
            images, conf=confidence, classes=[0], imgsz=size, max_det=1000, verbose=False
        )
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in results]
    return predict


def draw(image, boxes, audience):
    """Number the counted persons, show the audience as thin gray boxes."""
    annotated = image.copy()
    scale = max(image.shape[:2]) / 2000
    line, font_scale = max(1, round(2 * scale)), max(0.35, 0.5 * scale)
    for x1, y1, x2, y2 in audience.astype(int).tolist():
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (150, 150, 150), 1)
    for number, (x1, y1, x2, y2) in enumerate(boxes.astype(int).tolist(), 1):
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), line)
        label = str(number)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(annotated, (x1, y2 - th - 4), (x1 + tw + 4, y2), (0, 255, 0), -1)
        cv2.putText(annotated, label, (x1 + 2, y2 - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated


def count_persons(image, model_name, method, confidence, stage_distance):
    """Detect and count persons in an image."""
    if image is None:
        return None, "Bitte laden Sie ein Bild hoch."

    try:
        # Gradio liefert RGB, Ultralytics erwartet bei Arrays BGR
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        model = get_yolo(model_name)
        audience = np.zeros((0, 4))

        if method == FULL:
            boxes, _ = make_predictor(model, confidence)([bgr], 640)[0]
        else:
            predict = make_predictor(model, min(confidence, orchestra.GROUPING_CONFIDENCE))
            boxes, _, on_stage = orchestra.count_orchestra(
                bgr, predict, confidence, stage_distance
            )
            if method == ORCHESTRA:
                boxes, audience = boxes[on_stage], boxes[~on_stage]

        lines = [f"{len(boxes)} Personen gezählt"]
        if method == ORCHESTRA:
            lines.append(f"Nicht mitgezählt (Publikum): {len(audience)}")
        lines += [f"Verfahren: {method}", f"Modell: {model_name}"]
        return draw(image, boxes, audience), "\n".join(lines)

    except Exception as e:
        return None, f"Fehler: {str(e)}"


demo = gr.Interface(
    fn=count_persons,
    inputs=[
        gr.Image(label="Bild hochladen", type="numpy"),
        gr.Dropdown(choices=MODELS, value=DEFAULT_MODEL,
                    label="Modell (n=schnell, m=am genauesten)"),
        gr.Radio(choices=[ORCHESTRA, EVERYONE, FULL], value=ORCHESTRA, label="Verfahren"),
        gr.Slider(minimum=0.1, maximum=0.9, value=0.1, step=0.05, label="Konfidenz"),
        gr.Slider(minimum=0.8, maximum=2.0, value=orchestra.GROUP_DISTANCE, step=0.05,
                  label="Gruppenabstand (kleiner, wenn Publikum mitgezählt wird; "
                        "größer, wenn Musiker am Rand fehlen)"),
    ],
    outputs=[
        gr.Image(label="Ergebnis"),
        gr.Textbox(label="Anzahl")
    ],
    title="🎻 Orchester Personenzähler",
    description=(
        "Laden Sie ein Foto hoch, um die Personen auf der Bühne zu zählen. "
        "Das Publikum wird erkannt und getrennt ausgewiesen. Am besten das Foto "
        "in voller Auflösung verwenden."
    ),
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch()
