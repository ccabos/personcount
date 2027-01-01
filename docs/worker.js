/**
 * Führt YOLO (ONNX) in einem Worker aus, damit die Seite bedienbar bleibt.
 *
 * Nachrichten:
 *   {type: 'load', model, backend}          -> {type: 'ready'}   (model: ArrayBuffer)
 *   {type: 'predict', id, bitmap, size}     -> {type: 'result', id, detections}
 *   Fehler                                  -> {type: 'error', id, message}
 */
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const PERSON = 0;
const MIN_SCORE = 0.05;
const NMS_IOU = 0.7;
const STRIDE = 32;

let session = null;

async function load(model, backend) {
    importScripts(ORT_URL + (backend === 'webgpu' ? 'ort.webgpu.min.js' : 'ort.wasm.min.js'));
    ort.env.wasm.wasmPaths = ORT_URL;
    // Mehrere Threads bräuchten COOP/COEP-Header, die GitHub Pages nicht setzt.
    // Stattdessen startet app.js mehrere Worker.
    ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create(model, { executionProviders: [backend] });
}

/** Skaliert den Ausschnitt auf die Eingabegröße und füllt auf Vielfache von 32 auf. */
function toTensor(bitmap, size) {
    const scale = size / Math.max(bitmap.width, bitmap.height);
    const w = Math.round(bitmap.width * scale);
    const h = Math.round(bitmap.height * scale);
    const width = Math.ceil(w / STRIDE) * STRIDE;
    const height = Math.ceil(h / STRIDE) * STRIDE;
    const left = Math.floor((width - w) / 2);
    const top = Math.floor((height - h) / 2);

    const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = 'rgb(114, 114, 114)';
    ctx.fillRect(0, 0, width, height);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, left, top, w, h);

    const { data } = ctx.getImageData(0, 0, width, height);
    const pixels = width * height;
    const input = new Float32Array(3 * pixels);
    for (let i = 0; i < pixels; i++) {
        input[i] = data[4 * i] / 255;
        input[i + pixels] = data[4 * i + 1] / 255;
        input[i + 2 * pixels] = data[4 * i + 2] / 255;
    }
    return { tensor: new ort.Tensor('float32', input, [1, 3, height, width]), scale, left, top };
}

/** Liest Personen aus der Modellausgabe [1, 4 + Klassen, Anker]. */
function readPeople(output, { scale, left, top }, width, height) {
    const [, rows, anchors] = output.dims;
    const values = output.data;
    const clip = (value, max) => Math.min(Math.max(value, 0), max);
    const found = [];
    for (let i = 0; i < anchors; i++) {
        const score = values[(4 + PERSON) * anchors + i];
        if (score < MIN_SCORE) continue;
        let isPerson = true;
        for (let c = 4; c < rows && isPerson; c++) isPerson = values[c * anchors + i] <= score;
        if (!isPerson) continue;
        const [cx, cy, w, h] = [0, 1, 2, 3].map(r => values[r * anchors + i]);
        found.push({
            box: [
                clip((cx - w / 2 - left) / scale, width),
                clip((cy - h / 2 - top) / scale, height),
                clip((cx + w / 2 - left) / scale, width),
                clip((cy + h / 2 - top) / scale, height)
            ],
            score
        });
    }

    found.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of found) {
        if (!keep.some(k => Orchestra.iou(d.box, k.box) > NMS_IOU)) keep.push(d);
    }
    return keep;
}

async function predict(bitmap, size) {
    const input = toTensor(bitmap, size);
    const { width, height } = bitmap;
    bitmap.close();
    const results = await session.run({ [session.inputNames[0]]: input.tensor });
    const output = results[session.outputNames[0]];
    const detections = readPeople(output, input, width, height);
    output.dispose();
    return detections;
}

importScripts('orchestra.js');

onmessage = async ({ data }) => {
    try {
        if (data.type === 'load') {
            await load(data.model, data.backend);
            postMessage({ type: 'ready' });
        } else {
            postMessage({
                type: 'result', id: data.id, detections: await predict(data.bitmap, data.size)
            });
        }
    } catch (error) {
        postMessage({ type: 'error', id: data.id, message: String(error.message || error) });
    }
};
