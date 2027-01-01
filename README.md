# Orchester & Zuschauer Personenzähler

Zählt die Musiker auf Orchesterfotos, auch wenn rundherum Publikum sitzt.

## Web-Version

**[Jetzt im Browser testen](https://ccabos.github.io/personcount/)**

Läuft komplett im Browser, das Foto verlässt das Gerät nicht. Mit WebGPU (aktuelle
Versionen von Chrome, Edge und Safari) rechnet die Grafikkarte, sonst der Prozessor.
Das dauert dann je nach Gerät und Modell von einigen Sekunden bis zu einer Minute.

## So wird gezählt

Auf einem Foto des ganzen Saals ist ein Musiker nur etwa 100 Pixel hoch. Verkleinert
man das Bild auf die übliche Eingabegröße von YOLO (640 Pixel), bleiben davon 30
übrig, und fast niemand wird erkannt. Das Standardverfahren geht deshalb so vor:

1. Ein erster Durchlauf schätzt, wie groß die Personen auf diesem Foto sind.
2. Das Foto wird in passend große, überlappende Ausschnitte zerlegt und vergrößert.
3. Doppelte Treffer werden am Kopf erkannt, nicht am ganzen Körper. So bleiben dicht
   hintereinander sitzende Musiker getrennt.
4. Die Bühne wird vom Publikum getrennt: Musiker sitzen dicht beieinander, zum
   Publikum hin klafft eine Lücke.

Gemessen an sechs Fotos mit 23 bis 107 Personen auf der Bühne, Publikum auf allen
Seiten (von Hand nachgezählt, auf ein bis zwei Personen genau):

| | Foto 1 | Foto 2 | Foto 3 | Foto 4 | Foto 5 | Foto 6 |
|---|---|---|---|---|---|---|
| **Tatsächlich auf der Bühne** | **23** | **107** | **84** | **89** | **107** | **80** |
| Python (`yolo26m.pt`) | 24 | 106 | 86 | 90 | 107 | 81 |
| Web-Version (Small) | 23 | 110 | 82 | 87 | 106 | 85 |
| Früher: `yolov8n.pt` auf dem ganzen Bild | 12 | 3 | 2 | 2 | 1 | 2 |
| Früher: `yolov8m.pt` mit SAHI, samt Publikum | 92 | 101 | 74 | 115 | 114 | 117 |

Alle sechs Fotos stammen aus demselben Saal, und das Verfahren wurde an ihnen
eingestellt. In anderen Sälen kann das Ergebnis abweichen. Die Summe kann auch stimmen,
weil sich ein übersehener Musiker und ein Fehltreffer ausgleichen: In der Python-Version
wurden 98 % der Personen gefunden, 97 % der Treffer waren richtig. Das Ergebnisbild
nummeriert deshalb jede gezählte Person, damit man nachzählen kann.

Gezählt werden **alle Personen auf der Bühne**, auch Dirigent, Solisten und
Umblätterer.

## Installation

```bash
# Repository klonen
git clone <repository-url>
cd personcount

# Virtuelle Umgebung erstellen (empfohlen)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# oder: venv\Scripts\activate  # Windows

# Abhängigkeiten installieren
pip install -r requirements.txt
```

## Verwendung

### Kommandozeile

```bash
# Einzelnes Bild analysieren
python person_counter.py orchester.jpg

# Mit Ausgabe-Bild speichern
python person_counter.py konzert.png --save

# Ganzes Verzeichnis verarbeiten
python person_counter.py ./konzertbilder/

# Alle Personen zählen, auch das Publikum
python person_counter.py saal.jpg --all

# Kleineres Modell, etwa dreimal so schnell
python person_counter.py orchester.jpg --model yolo26s.pt --confidence 0.1
```

### Als Python-Modul

```python
from person_counter import PersonCounter

counter = PersonCounter()

result = counter.count_persons("orchester.jpg", save_output=True)
print(f"Auf der Bühne: {result['stage_count']}, Publikum: {result['audience_count']}")

# Verzeichnis verarbeiten
results = counter.count_persons_in_directory("./bilder/", save_output=True)

# Ergebnisbild ohne zweiten Modelldurchlauf erzeugen
counter.visualize_result("orchester.jpg", output_path="ergebnis.jpg", result=result)
```

## Modelle

| Modell | Konfidenz | Zeit pro Foto (4 CPU-Kerne) | Empfehlung |
|--------|-----------|-----------------------------|------------|
| `yolo26n.pt` | 0.15 | 2–4 s | Nur als Vorschau, zählt oft 5–10 % daneben |
| `yolo26s.pt` | 0.1 | 5–8 s | Guter Kompromiss |
| `yolo26m.pt` | 0.15 | 16–20 s | **Standard** |
| `yolo26l.pt`, `yolo26x.pt` | 0.15 | länger | Nicht systematisch verglichen |

## Parameter

| Parameter | Kurz | Standard | Beschreibung |
|-----------|------|----------|--------------|
| `--model` | `-m` | yolo26m.pt | YOLO-Modellname |
| `--confidence` | `-c` | 0.15 | Mindest-Konfidenz (0.0-1.0) |
| `--strategy` | - | orchestra | `orchestra`, `full` (ganzes Bild auf einmal) oder `sahi` |
| `--all` | `-a` | False | Auch das Publikum mitzählen |
| `--stage-distance` | - | 1.15 | Größter Abstand zwischen Nachbarn auf der Bühne, in Personenhöhen |
| `--save` | `-s` | False | Annotiertes Bild speichern |
| `--output` | `-o` | - | Ausgabepfad für Bild |
| `--quiet` | `-q` | False | Weniger Ausgaben |
| `--sahi` | - | False | Kurzform für `--strategy sahi` |
| `--slice-size` | - | 640 | SAHI-Kachelgröße in Pixeln |
| `--slice-overlap` | - | 0.2 | SAHI-Kachelüberlappung (0.0-1.0) |

## Tipps für Orchesterfotos

1. **Volle Auflösung**: Das Originalfoto verwenden, nicht die verkleinerte Fassung aus
   einem Messenger.
2. **Erhöhter Standpunkt**: Was verdeckt ist, kann niemand zählen. Von oben fotografiert
   sind die hinteren Reihen besser zu sehen.
3. **Publikum wird mitgezählt**: `--stage-distance` verkleinern (z.B. 1.0).
4. **Musiker am Rand fehlen** (im Ergebnisbild grau statt grün): `--stage-distance`
   vergrößern (z.B. 1.25).
5. **Musiker werden gar nicht erkannt**: `--confidence` senken. Bei zu vielen
   Fehltreffern erhöhen.

SAHI (`--sahi`) bleibt zum Vergleich erhalten. Es arbeitet mit festen Kacheln, ohne
Anpassung an die Personengröße und ohne Trennung vom Publikum.

## Hugging Face Space

Der Space unter `huggingface/` bietet dasselbe Verfahren mit Gradio-Oberfläche.

1. Neuen Space anlegen auf <https://huggingface.co/new-space> (SDK: **Gradio**) oder den
   bestehenden öffnen (z.B. <https://huggingface.co/spaces/Ccab/orchcount>).
2. Tab **Files** → **Add file** → **Upload files**.
3. **Alle vier Dateien** aus `huggingface/` ablegen: `app.py`, `orchestra.py`,
   `requirements.txt` und `README.md`.
4. Commit bestätigen. Der Space baut danach neu (~2–5 min), bei Fehlern hilft der Tab
   **Logs**.

Auf der kostenlosen CPU-Stufe ist `yolo26s.pt` voreingestellt.

`huggingface/orchestra.py` ist eine Kopie von `orchestra.py`, ein Test prüft, dass beide
gleich sind. Nach Änderungen: `cp orchestra.py huggingface/`.

## Web-Version lokal starten

```bash
python -m http.server 8000 --directory docs
```

Dann <http://localhost:8000> öffnen. Der Modus „Python-Backend“ braucht zusätzlich
`python api_server.py`. Die Modelle in `docs/models/` erzeugt `export_web_models.py`.

## Beispiel-Ausgabe

```
$ python person_counter.py konzert.jpg --save

Lade YOLO-Modell: yolo26m.pt...
Modell erfolgreich geladen.

========================================
Bild: konzert.jpg
Erkannte Personen: 86
Nicht mitgezählt (Publikum): 233
Durchschnittliche Konfidenz: 54.79%
Annotiertes Bild: konzert_counted.jpg
========================================
```

## Lizenz

MIT License

Ultralytics und die YOLO-Modelle, auch die in `docs/models/`, stehen unter der
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
