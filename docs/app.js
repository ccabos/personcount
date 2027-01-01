/**
 * Orchester & Zuschauer Personenzähler
 * Personenerkennung mit YOLO im Browser oder über das Python-Backend
 */

// Größte Kantenlänge des Ergebnisbilds (iOS begrenzt die Canvas-Fläche)
const MAX_CANVAS = 4000;

const MODELS = {
    browser: [
        { file: 'yolo26s.onnx', name: 'YOLO26 Small (Genau, 19 MB)', confidence: 10 },
        { file: 'yolo26n.onnx', name: 'YOLO26 Nano (Schnell, 5 MB)', confidence: 18 }
    ],
    backend: [
        { file: 'yolo26m.pt', name: 'YOLO26 Medium (Empfohlen)', confidence: 15 },
        { file: 'yolo26s.pt', name: 'YOLO26 Small (Schneller)', confidence: 10 },
        { file: 'yolo26n.pt', name: 'YOLO26 Nano (Am schnellsten)', confidence: 15 },
        { file: 'yolo26l.pt', name: 'YOLO26 Large', confidence: 15 },
        { file: 'yolo26x.pt', name: 'YOLO26 XLarge', confidence: 15 }
    ]
};

class PersonCounter {
    constructor() {
        for (const id of [
            'uploadArea', 'fileInput', 'resultSection', 'loadingSection', 'loadingText',
            'outputCanvas', 'personCount', 'countLabel', 'audienceCount', 'processingTime',
            'avgConfidence', 'detectionList', 'modeSelect', 'modelSelect', 'scopeSelect',
            'modelStatus', 'confidenceSlider', 'confidenceValue', 'backendUrl',
            'backendUrlContainer'
        ]) {
            this[id] = document.getElementById(id);
        }

        this.detector = null;
        this.file = null;
        // Zuletzt im Browser erkannt: {image, detections, elapsed}
        this.detected = null;
        // Zählt Aufträge, damit überholte Ergebnisse nicht mehr angezeigt werden
        this.job = 0;

        this.setupEventListeners();
        this.changeMode();
    }

    get mode() {
        return this.modeSelect.value;
    }

    get model() {
        return MODELS[this.mode].find(m => m.file === this.modelSelect.value);
    }

    get confidence() {
        return this.confidenceSlider.value / 100;
    }

    get stageOnly() {
        return this.scopeSelect.value === 'stage';
    }

    setupEventListeners() {
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.fileInput.addEventListener('change', () => {
            if (this.fileInput.files[0]) this.processFile(this.fileInput.files[0]);
            // Sonst löst dieselbe Datei beim nächsten Mal kein Ereignis aus
            this.fileInput.value = '';
        });

        this.uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.uploadArea.classList.add('dragover');
        });
        this.uploadArea.addEventListener('dragleave', () => {
            this.uploadArea.classList.remove('dragover');
        });
        this.uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            this.uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files[0]) this.processFile(e.dataTransfer.files[0]);
        });

        this.modeSelect.addEventListener('change', () => this.changeMode());
        this.modelSelect.addEventListener('change', () => this.changeModel());
        this.scopeSelect.addEventListener('change', () => this.updateCount());
        this.confidenceSlider.addEventListener('input', () => {
            this.confidenceValue.textContent = `${this.confidenceSlider.value}%`;
            // Im Browser genügt neues Filtern, das Backend fragt erst beim Loslassen
            if (this.mode === 'browser') this.updateCount();
        });
        this.confidenceSlider.addEventListener('change', () => {
            if (this.mode === 'backend') this.updateCount();
        });
        this.backendUrl.addEventListener('change', () => this.updateCount());
    }

    changeMode() {
        this.backendUrlContainer.style.display = this.mode === 'backend' ? '' : 'none';
        this.modelSelect.replaceChildren(
            ...MODELS[this.mode].map(({ file, name }) => new Option(name, file)));
        return this.changeModel();
    }

    async changeModel() {
        const job = ++this.job;
        this.detected = null;
        this.confidenceSlider.value = this.model.confidence;
        this.confidenceValue.textContent = `${this.model.confidence}%`;
        this.detector?.close();
        this.detector = null;

        if (this.mode === 'browser') {
            this.setStatus(`Lade ${this.model.name}...`, 'loading');
            this.showLoading(`${this.model.name} wird geladen...`);
            try {
                const detector = await Detector.load(`models/${this.model.file}`);
                if (job !== this.job) {
                    detector.close();
                    return;
                }
                this.detector = detector;
            } catch (error) {
                if (job !== this.job) return;
                console.error('Fehler beim Laden des Modells:', error);
                this.setStatus('Fehler beim Laden des Modells. Bitte Seite neu laden.', 'error');
                this.hideLoading();
                return;
            }
            this.setStatus(this.detector.backend === 'webgpu'
                ? 'Bereit, rechnet auf der Grafikkarte'
                : 'Bereit, rechnet auf dem Prozessor (ohne WebGPU deutlich langsamer)');
            this.hideLoading();
        } else {
            this.setStatus('Bilder werden an das Python-Backend geschickt');
            this.hideLoading();
        }

        if (this.file) await this.processFile(this.file);
    }

    async processFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Bitte wählen Sie eine Bilddatei aus.');
            return;
        }
        this.file = file;
        if (this.mode === 'backend') return this.processWithBackend(file);
        // Solange das Modell lädt, merkt changeModel() sich das Bild
        if (this.detector) return this.processWithBrowser(file);
    }

    /** Übernimmt geänderte Einstellungen für das aktuelle Bild. */
    updateCount() {
        if (!this.file) return;
        if (this.mode === 'backend') return this.processWithBackend(this.file);
        if (this.detected) this.showBrowserResult();
    }

    // ===== Erkennung im Browser =====

    async processWithBrowser(file) {
        const job = ++this.job;
        this.detected = null;
        this.detector.cancel();
        this.showLoading('Personen werden erkannt...');
        try {
            const image = await createImageBitmap(file);
            const start = performance.now();
            const detections = await Orchestra.detectPeople(
                image.width, image.height,
                (area, size) => this.detector.predict(image, area, size),
                this.confidenceSlider.min / 100,
                (done, total) => {
                    if (job !== this.job) return;
                    this.loadingText.textContent = total
                        ? `Bildausschnitt ${done} von ${total} untersucht...`
                        : 'Größe der Personen wird geschätzt...';
                });
            if (job !== this.job) return;
            this.detected = { image, detections, elapsed: performance.now() - start };
            this.showBrowserResult();
            this.showResult();
        } catch (error) {
            if (job !== this.job) return;
            this.hideLoading();
            console.error('Fehler bei der Erkennung:', error);
            alert(`Fehler bei der Erkennung: ${error.message}`);
        }
    }

    showBrowserResult() {
        const { image, detections, elapsed } = this.detected;
        const { stage, audience } = Orchestra.splitStage(
            detections, image.width, image.height, this.confidence);
        const counted = this.stageOnly ? stage : [...stage, ...audience];

        this.drawDetections(image, counted, this.stageOnly ? audience : []);
        this.updateResults(counted.map(d => d.score), audience.length, elapsed);
    }

    // ===== Erkennung im Backend =====

    async processWithBackend(file) {
        const job = ++this.job;
        this.showLoading('Sende an YOLO-Backend...');

        const formData = new FormData();
        formData.append('image', file);
        const backendUrl = this.backendUrl.value.replace(/\/$/, '');
        const query = new URLSearchParams({
            model: this.model.file,
            confidence: this.confidence,
            stage_only: this.stageOnly,
            annotate: true
        });

        try {
            const start = performance.now();
            const response = await fetch(`${backendUrl}/api/detect?${query}`, {
                method: 'POST',
                body: formData
            });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || 'Backend-Fehler');
            const elapsed = performance.now() - start;

            const annotated = await (await fetch(result.annotated_image)).blob();
            const image = await createImageBitmap(annotated);
            if (job !== this.job) return;
            this.drawDetections(image, [], []);
            this.updateResults(
                result.detections.map(d => d.confidence), result.audience_count, elapsed);
            this.showResult();
        } catch (error) {
            if (job !== this.job) return;
            this.hideLoading();
            console.error('Backend-Fehler:', error);
            if (error instanceof TypeError) {
                alert(`Backend nicht erreichbar unter ${backendUrl}\n\nStarten Sie den Server mit:\npython api_server.py`);
            } else {
                alert(`Fehler: ${error.message}`);
            }
        }
    }

    // ===== Anzeige =====

    /** Gezählte Personen nummeriert in Grün, das Publikum dünn in Grau. */
    drawDetections(image, counted, others) {
        const zoom = Math.min(1, MAX_CANVAS / Math.max(image.width, image.height));
        this.outputCanvas.width = Math.round(image.width * zoom);
        this.outputCanvas.height = Math.round(image.height * zoom);
        const ctx = this.outputCanvas.getContext('2d');
        ctx.drawImage(image, 0, 0, this.outputCanvas.width, this.outputCanvas.height);

        const scale = Math.max(this.outputCanvas.width, this.outputCanvas.height) / 2000;
        const fontSize = Math.max(10, Math.round(14 * scale));
        const corners = box => box.map(v => v * zoom);

        ctx.strokeStyle = 'rgb(150, 150, 150)';
        ctx.lineWidth = Math.max(1, scale);
        for (const { box } of others) {
            const [x1, y1, x2, y2] = corners(box);
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        }

        ctx.font = `bold ${fontSize}px Arial, sans-serif`;
        ctx.textBaseline = 'middle';
        ctx.lineWidth = Math.max(1, 2 * scale);
        counted.forEach(({ box }, index) => {
            const [x1, y1, x2, y2] = corners(box);
            ctx.strokeStyle = 'rgb(0, 255, 0)';
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            // Nummer an die Unterkante, damit die Köpfe zum Nachzählen frei bleiben
            const label = String(index + 1);
            ctx.fillStyle = 'rgb(0, 255, 0)';
            ctx.fillRect(x1, y2 - fontSize - 2, ctx.measureText(label).width + 4, fontSize + 2);
            ctx.fillStyle = 'black';
            ctx.fillText(label, x1 + 2, y2 - fontSize / 2 - 1);
        });
    }

    updateResults(scores, audience, elapsed) {
        this.personCount.textContent = scores.length;
        this.countLabel.textContent = this.stageOnly ? 'Personen auf der Bühne' : 'Personen insgesamt';
        this.audienceCount.textContent = audience;
        this.processingTime.textContent = `${(elapsed / 1000).toFixed(1)} s`;
        this.avgConfidence.textContent = scores.length
            ? `${(scores.reduce((sum, s) => sum + s, 0) / scores.length * 100).toFixed(1)}%`
            : '-';

        this.detectionList.innerHTML = scores.map((score, i) => {
            const level = score >= 0.7 ? 'high' : score >= 0.4 ? 'medium' : 'low';
            return `
                <div class="detection-item">
                    <span class="detection-id">Person #${i + 1}</span>
                    <span class="detection-confidence ${level}">${(score * 100).toFixed(1)}%</span>
                </div>
            `;
        }).join('');
    }

    setStatus(text, state = '') {
        this.modelStatus.textContent = text;
        this.modelStatus.className = `model-status ${state}`;
    }

    showLoading(text) {
        this.loadingText.textContent = text;
        this.loadingSection.style.display = 'block';
        this.resultSection.style.display = 'none';
    }

    hideLoading() {
        this.loadingSection.style.display = 'none';
    }

    showResult() {
        this.hideLoading();
        this.resultSection.style.display = 'block';
        this.resultSection.scrollIntoView({ behavior: 'smooth' });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new PersonCounter();
});
