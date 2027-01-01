#!/usr/bin/env python3
"""
Orchester & Zuschauer Personenzähler
====================================
Ein Tool zur Zählung von Personen auf Fotos von Orchestern oder Zuschauerräumen
unter Verwendung von YOLO (You Only Look Once) für die Objekterkennung.

Das Standardverfahren ("orchestra", siehe orchestra.py) passt Kacheln an die
Personengröße an und trennt Bühne und Publikum. Alternativ stehen die einfache
Ganzbild-Erkennung ("full") und SAHI ("sahi") zur Verfügung.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

import orchestra

STRATEGIES = ("orchestra", "full", "sahi")
DEFAULT_MODEL = "yolo26m.pt"
DEFAULT_CONFIDENCE = 0.15


class PersonCounter:
    """Zählt Personen auf Bildern mit YOLO-Objekterkennung."""

    # COCO-Klassen-ID für "person"
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        confidence: float = DEFAULT_CONFIDENCE,
        use_sahi: bool = False,
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_height_ratio: float = 0.2,
        overlap_width_ratio: float = 0.2,
        device: Optional[str] = None,
        strategy: Optional[str] = None,
        stage_only: bool = True,
        stage_distance: float = orchestra.GROUP_DISTANCE,
    ):
        """
        Initialisiert den PersonCounter.

        Args:
            model_name: Name des YOLO-Modells (z.B. yolo26n.pt, yolo26m.pt, yolo26x.pt)
            confidence: Mindest-Konfidenz für die Erkennung (0.0 - 1.0)
            use_sahi: Kurzform für strategy="sahi".
            slice_height: Höhe der SAHI-Kacheln in Pixeln (nur bei use_sahi=True).
            slice_width: Breite der SAHI-Kacheln in Pixeln (nur bei use_sahi=True).
            overlap_height_ratio: Überlappung der Kacheln in Höhe (0.0-1.0).
            overlap_width_ratio: Überlappung der Kacheln in Breite (0.0-1.0).
            device: Gerät für die Inferenz ("cpu" / "cuda" / "mps"). None = auto.
            strategy: "orchestra" (Standard), "full" (Ganzbild) oder "sahi".
            stage_only: Nur Personen auf der Bühne zählen. False zählt auch das
                Publikum. Wirkt nur bei strategy="orchestra".
            stage_distance: Größter Abstand benachbarter Musiker in Personenhöhen.
                Kleiner wählen, wenn Publikum mitgezählt wird, größer, wenn
                Musiker am Rand fehlen.
        """
        if strategy is None:
            strategy = "sahi" if use_sahi else "orchestra"
        if strategy not in STRATEGIES:
            raise ValueError(f"Unbekanntes Verfahren: {strategy}. Möglich: {STRATEGIES}")

        self.model_name = model_name
        self.confidence = confidence
        self.strategy = strategy
        self.stage_only = stage_only
        self.stage_distance = stage_distance
        self.use_sahi = strategy == "sahi"
        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_height_ratio = overlap_height_ratio
        self.overlap_width_ratio = overlap_width_ratio
        self.device = device

        print(f"Lade YOLO-Modell: {model_name}...")
        self.model = YOLO(model_name)
        print("Modell erfolgreich geladen.")

        self.sahi_model = None
        if self.use_sahi:
            self.sahi_model = self._load_sahi_model()

    def _load_sahi_model(self):
        """Lädt das SAHI-Detektor-Wrapper für das YOLO-Modell."""
        try:
            from sahi import AutoDetectionModel
        except ImportError as exc:
            raise ImportError(
                "SAHI ist nicht installiert. Bitte installieren mit: "
                "pip install sahi"
            ) from exc

        # SAHI unterstützt sowohl 'ultralytics' (neuere Versionen) als auch
        # 'yolov8' (ältere Versionen) als Modelltyp.
        model_type_candidates = ("ultralytics", "yolov8")
        last_error: Optional[Exception] = None
        for model_type in model_type_candidates:
            try:
                print(f"Lade SAHI-Modell ({model_type}): {self.model_name}...")
                detection_model = AutoDetectionModel.from_pretrained(
                    model_type=model_type,
                    model_path=self.model_name,
                    confidence_threshold=self.confidence,
                    device=self.device,
                )
                print("SAHI-Modell erfolgreich geladen.")
                return detection_model
            except Exception as exc:  # pragma: no cover - depends on sahi version
                last_error = exc
                continue

        raise RuntimeError(
            f"Konnte SAHI-Detektor nicht initialisieren: {last_error}"
        )

    def _predict_sahi(self, image_path: str):
        """
        Führt SAHI-basierte sliced inference durch und liefert (confidences, bboxes).
        """
        from sahi.predict import get_sliced_prediction

        prediction = get_sliced_prediction(
            image_path,
            self.sahi_model,
            slice_height=self.slice_height,
            slice_width=self.slice_width,
            overlap_height_ratio=self.overlap_height_ratio,
            overlap_width_ratio=self.overlap_width_ratio,
            verbose=0,
        )

        confidences: list = []
        bboxes: list = []
        for obj in prediction.object_prediction_list:
            if obj.category.id != self.PERSON_CLASS_ID:
                continue
            bbox = obj.bbox.to_xyxy()
            confidences.append(float(obj.score.value))
            bboxes.append([float(c) for c in bbox])

        return confidences, bboxes

    def _predict_batch(self, images: list, size: int) -> list:
        """Detektor-Schnittstelle für orchestra.count_orchestra."""
        results = self.model(
            images,
            conf=min(self.confidence, orchestra.GROUPING_CONFIDENCE),
            classes=[self.PERSON_CLASS_ID],
            imgsz=size,
            max_det=1000,
            device=self.device,
            verbose=False,
        )
        return [
            (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in results
        ]

    def _detect(self, image_path: str) -> dict:
        """Führt die Erkennung mit dem gewählten Verfahren durch."""
        stage_count = audience_count = None
        audience_boxes: list = []

        if self.strategy == "sahi":
            confidences, bboxes = self._predict_sahi(image_path)
        elif self.strategy == "full":
            result = self.model(
                image_path,
                conf=self.confidence,
                classes=[self.PERSON_CLASS_ID],  # Nur Personen erkennen
                verbose=False,
            )[0]
            boxes = result.boxes
            confidences = boxes.conf.cpu().numpy().tolist() if len(boxes) > 0 else []
            bboxes = boxes.xyxy.cpu().numpy().tolist() if len(boxes) > 0 else []
        else:
            image = self._read_image(image_path)
            boxes, scores, on_stage = orchestra.count_orchestra(
                image, self._predict_batch, self.confidence, self.stage_distance
            )
            stage_count = int(on_stage.sum())
            audience_count = int((~on_stage).sum())
            if self.stage_only:
                audience_boxes = boxes[~on_stage].tolist()
                boxes, scores = boxes[on_stage], scores[on_stage]
            confidences, bboxes = scores.tolist(), boxes.tolist()

        return {
            "image_path": str(image_path),
            "person_count": len(bboxes),
            "confidences": confidences,
            "bounding_boxes": bboxes,
            "stage_count": stage_count,
            "audience_count": audience_count,
            "audience_boxes": audience_boxes,
            "output_path": None,
            "strategy": self.strategy,
            "used_sahi": self.use_sahi,
        }

    @staticmethod
    def _read_image(image_path: str) -> np.ndarray:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Bild konnte nicht gelesen werden: {image_path}")
        return image

    def _draw_detections(self, image: np.ndarray, result: dict) -> np.ndarray:
        """Zeichnet gezählte Personen nummeriert ein, das Publikum dünn in Grau."""
        annotated = image.copy()
        scale = max(image.shape[:2]) / 2000
        line = max(1, round(2 * scale))
        font_scale = max(0.35, 0.5 * scale)

        for bbox in result.get("audience_boxes", []):
            x1, y1, x2, y2 = (int(v) for v in bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (150, 150, 150), 1)

        for number, bbox in enumerate(result["bounding_boxes"], 1):
            x1, y1, x2, y2 = (int(v) for v in bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), line)
            # Nummer an die Unterkante, damit die Köpfe zum Nachzählen frei bleiben
            label = str(number)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(annotated, (x1, y2 - th - 4), (x1 + tw + 4, y2), (0, 255, 0), -1)
            cv2.putText(
                annotated, label, (x1 + 2, y2 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA,
            )
        return annotated

    def count_persons(self, image_path: str, save_output: bool = False) -> dict:
        """
        Zählt die Personen auf einem Bild.

        Args:
            image_path: Pfad zum Eingabebild
            save_output: Ob das annotierte Bild gespeichert werden soll

        Returns:
            Dictionary mit Zählergebnis und Details. ``stage_count`` und
            ``audience_count`` sind nur beim Verfahren "orchestra" gesetzt.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Bild nicht gefunden: {image_path}")

        result = self._detect(str(image_path))

        if save_output:
            output_path = image_path.parent / f"{image_path.stem}_counted{image_path.suffix}"
            annotated = self._draw_detections(self._read_image(str(image_path)), result)
            cv2.imwrite(str(output_path), annotated)
            result["output_path"] = str(output_path)

        return result

    def count_persons_in_directory(
        self,
        directory: str,
        save_output: bool = False,
        extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    ) -> list:
        """
        Zählt Personen in allen Bildern eines Verzeichnisses.

        Args:
            directory: Pfad zum Verzeichnis
            save_output: Ob annotierte Bilder gespeichert werden sollen
            extensions: Erlaubte Dateierweiterungen

        Returns:
            Liste mit Ergebnissen für jedes Bild
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Verzeichnis nicht gefunden: {directory}")

        results = []
        image_files = [
            f for f in directory.iterdir()
            if f.suffix.lower() in extensions
        ]

        print(f"Gefundene Bilder: {len(image_files)}")

        for i, image_file in enumerate(sorted(image_files), 1):
            print(f"Verarbeite [{i}/{len(image_files)}]: {image_file.name}...")
            try:
                result = self.count_persons(str(image_file), save_output)
                results.append(result)
                print(f"  -> {result['person_count']} Person(en) erkannt")
            except Exception as e:
                print(f"  -> Fehler: {e}")
                results.append({
                    "image_path": str(image_file),
                    "error": str(e)
                })

        return results

    def visualize_result(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        show_count: bool = True,
        result: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Visualisiert die Erkennungsergebnisse mit Bounding-Boxes.

        Args:
            image_path: Pfad zum Eingabebild
            output_path: Optionaler Pfad zum Speichern des Ergebnisses
            show_count: Ob die Gesamtzahl angezeigt werden soll
            result: Ergebnis von count_persons, um die Erkennung nicht zu wiederholen

        Returns:
            Annotiertes Bild als numpy-Array
        """
        if result is None:
            result = self._detect(image_path)
        annotated_frame = self._draw_detections(self._read_image(image_path), result)
        person_count = result["person_count"]

        if show_count:
            # Zähler-Text hinzufügen
            text = f"Personen: {person_count}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 3
            color = (0, 255, 0)  # Grün

            # Text-Hintergrund
            (text_width, text_height), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )
            cv2.rectangle(
                annotated_frame,
                (10, 10),
                (20 + text_width, 20 + text_height + baseline),
                (0, 0, 0),
                -1
            )
            cv2.putText(
                annotated_frame,
                text,
                (15, 15 + text_height),
                font,
                font_scale,
                color,
                thickness
            )

        if output_path:
            cv2.imwrite(output_path, annotated_frame)

        return annotated_frame


def print_summary(results: list) -> None:
    """Gibt eine Zusammenfassung der Ergebnisse aus."""
    print("\n" + "=" * 60)
    print("ZUSAMMENFASSUNG")
    print("=" * 60)

    total_persons = 0
    successful = 0
    failed = 0

    for r in results:
        if "error" in r:
            failed += 1
        else:
            successful += 1
            total_persons += r["person_count"]

    print(f"Verarbeitete Bilder: {len(results)}")
    print(f"  - Erfolgreich: {successful}")
    print(f"  - Fehlgeschlagen: {failed}")
    print(f"Gesamtzahl erkannter Personen: {total_persons}")

    if successful > 0:
        avg = total_persons / successful
        print(f"Durchschnitt pro Bild: {avg:.1f}")

    print("=" * 60)


def main():
    """Hauptfunktion für die Kommandozeilennutzung."""
    parser = argparse.ArgumentParser(
        description="Zählt Personen auf Orchesterfotos oder Zuschauerbildern mit YOLO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiele:
  python person_counter.py foto.jpg
  python person_counter.py konzert.png --save
  python person_counter.py ./bilder/ --model yolo26x.pt --confidence 0.3
  python person_counter.py orchester.jpg --save --output ergebnis.jpg
  python person_counter.py konzertsaal.jpg --all       (Publikum mitzählen)
        """
    )

    parser.add_argument(
        "input",
        help="Pfad zu einem Bild oder Verzeichnis mit Bildern"
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help="YOLO-Modell (yolo26n.pt=schnell, yolo26m.pt=Standard, yolo26x.pt=groß)"
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Mindest-Konfidenz für Erkennung (0.0-1.0, Standard: {DEFAULT_CONFIDENCE})"
    )
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Speichere annotiertes Bild mit Bounding-Boxes"
    )
    parser.add_argument(
        "--output", "-o",
        help="Ausgabepfad für annotiertes Bild (nur bei einzelnem Bild)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Weniger Ausgaben"
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        help="Zählverfahren: orchestra (Standard), full (Ganzbild) oder sahi"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Alle Personen zählen, nicht nur die auf der Bühne"
    )
    parser.add_argument(
        "--stage-distance",
        type=float,
        default=orchestra.GROUP_DISTANCE,
        help="Größter Abstand benachbarter Musiker in Personenhöhen (Standard: "
             f"{orchestra.GROUP_DISTANCE}). Kleiner, wenn Publikum mitgezählt wird, "
             "größer, wenn Musiker am Rand fehlen"
    )
    parser.add_argument(
        "--sahi",
        action="store_true",
        help="Kurzform für --strategy sahi"
    )
    parser.add_argument(
        "--slice-size",
        type=int,
        default=640,
        help="Kachelgröße für SAHI in Pixeln (Standard: 640)"
    )
    parser.add_argument(
        "--slice-overlap",
        type=float,
        default=0.2,
        help="Überlappung der SAHI-Kacheln (0.0-1.0, Standard: 0.2)"
    )

    args = parser.parse_args()

    # PersonCounter initialisieren
    counter = PersonCounter(
        model_name=args.model,
        confidence=args.confidence,
        use_sahi=args.sahi,
        slice_height=args.slice_size,
        slice_width=args.slice_size,
        overlap_height_ratio=args.slice_overlap,
        overlap_width_ratio=args.slice_overlap,
        strategy=args.strategy,
        stage_only=not args.all,
        stage_distance=args.stage_distance,
    )

    input_path = Path(args.input)

    if input_path.is_file():
        # Einzelnes Bild verarbeiten
        result = counter.count_persons(str(input_path), save_output=args.save)

        if args.output:
            counter.visualize_result(str(input_path), args.output, result=result)
            result["output_path"] = args.output

        print(f"\n{'=' * 40}")
        print(f"Bild: {result['image_path']}")
        print(f"Erkannte Personen: {result['person_count']}")
        if result['stage_count'] is not None:
            print(f"Davon auf der Bühne: {result['stage_count']}" if args.all
                  else f"Nicht mitgezählt (Publikum): {result['audience_count']}")
        elif result['used_sahi']:
            print("Modus: SAHI (sliced inference)")

        if result['confidences'] and not args.quiet:
            avg_conf = sum(result['confidences']) / len(result['confidences'])
            print(f"Durchschnittliche Konfidenz: {avg_conf:.2%}")

        if result['output_path']:
            print(f"Annotiertes Bild: {result['output_path']}")

        print(f"{'=' * 40}\n")

    elif input_path.is_dir():
        # Verzeichnis verarbeiten
        results = counter.count_persons_in_directory(
            str(input_path),
            save_output=args.save
        )
        print_summary(results)

    else:
        print(f"Fehler: '{args.input}' ist weder eine Datei noch ein Verzeichnis.")
        sys.exit(1)


if __name__ == "__main__":
    main()
