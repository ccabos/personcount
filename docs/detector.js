/**
 * Verteilt Bildausschnitte auf einen oder mehrere YOLO-Worker.
 */
class Detector {
    /** Lädt das Modell, nach Möglichkeit auf der Grafikkarte (WebGPU). */
    static async load(url) {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Modell nicht ladbar: ${url} (${response.status})`);
        const model = await response.arrayBuffer();
        if (await Detector.hasWebGpu()) {
            try {
                return await new Detector(model, 'webgpu', 1).start();
            } catch (error) {
                console.warn('WebGPU nicht nutzbar, rechne auf dem Prozessor:', error);
            }
        }
        const workers = Math.min(Math.max(Math.floor((navigator.hardwareConcurrency || 2) / 2), 1), 4);
        return new Detector(model, 'wasm', workers).start();
    }

    static async hasWebGpu() {
        try {
            return Boolean(navigator.gpu && await navigator.gpu.requestAdapter());
        } catch {
            return false;
        }
    }

    constructor(model, backend, workers) {
        this.model = model;
        this.backend = backend;
        this.workers = Array.from({ length: workers }, () => new Worker('worker.js'));
        this.idle = [];
        this.waiting = [];
    }

    async start() {
        try {
            await Promise.all(this.workers.map(async worker => {
                await this.request(worker, { type: 'load', model: this.model, backend: this.backend });
                this.idle.push(worker);
            }));
            return this;
        } catch (error) {
            this.close();
            throw error;
        }
    }

    /** Jeder Worker bearbeitet immer nur eine Anfrage. */
    request(worker, message, transfer = []) {
        return new Promise((resolve, reject) => {
            worker.onmessage = ({ data }) =>
                data.type === 'error' ? reject(new Error(data.message)) : resolve(data);
            worker.onerror = event => reject(new Error(event.message || 'Worker abgestürzt'));
            worker.postMessage(message, transfer);
        });
    }

    async predict(image, [x1, y1, x2, y2], size) {
        const worker = this.idle.pop()
            || await new Promise(resolve => this.waiting.push(resolve));
        try {
            const bitmap = await createImageBitmap(image, x1, y1, x2 - x1, y2 - y1);
            const { detections } = await this.request(
                worker, { type: 'predict', bitmap, size }, [bitmap]);
            return detections;
        } finally {
            const next = this.waiting.shift();
            if (next) next(worker);
            else this.idle.push(worker);
        }
    }

    /** Vergisst alle Anfragen, die noch auf einen freien Worker warten. */
    cancel() {
        this.waiting = [];
    }

    close() {
        this.workers.forEach(worker => worker.terminate());
    }
}
