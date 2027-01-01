/**
 * Zählverfahren für Orchesterfotos, Browser-Fassung von orchestra.py.
 *
 * Die Erklärung der Schritte und Konstanten steht dort. Beide Fassungen müssen
 * dieselben Ergebnisse liefern, tests/test_web.py vergleicht sie.
 *
 * Eine Detektion ist {box: [x1, y1, x2, y2], score}.
 */
const Orchestra = (() => {
    const TILE_HEIGHTS = 3.4;
    const OVERLAP_HEIGHTS = 1.15;
    const MIN_TILE = 256;
    const OVERVIEW_SIZE = 1920;
    const TILE_INPUT_SIZE = 1024;
    const HEAD_IOU = 0.45;
    const BODY_IOU = 0.8;
    const GROUP_DISTANCE = 1.15;
    const GROUP_CONTACT = 0.2;
    const LONER_DISTANCE = 2.0;
    const LONER_GROUP = 2;
    const GROUPING_CONFIDENCE = 0.1;

    // Quantil mit linearer Interpolation wie numpy.percentile
    function quantile(values, q) {
        const sorted = [...values].sort((a, b) => a - b);
        const position = (sorted.length - 1) * q;
        const low = Math.floor(position);
        const high = Math.ceil(position);
        return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
    }

    // Rundet .5 zur geraden Zahl wie Python
    function round(value) {
        const floor = Math.floor(value);
        if (value - floor !== 0.5) return Math.round(value);
        return floor % 2 === 0 ? floor : floor + 1;
    }

    function estimatePersonHeight(detections, minConfidence = 0.25) {
        const heights = detections
            .filter(d => d.score >= minConfidence)
            .map(d => d.box[3] - d.box[1]);
        return heights.length ? quantile(heights, 0.85) : null;
    }

    function tileGrid(width, height, tile, overlap) {
        const starts = length => {
            if (length <= tile) return [0];
            const count = Math.ceil((length - tile) / Math.max(1, tile - overlap)) + 1;
            return Array.from({ length: count }, (_, i) => round(i * (length - tile) / (count - 1)));
        };
        const columns = starts(width);
        return starts(height).flatMap(y =>
            columns.map(x => [x, y, Math.min(x + tile, width), Math.min(y + tile, height)]));
    }

    function dropCutBoxes(detections, [x1, y1, x2, y2], width, height, margin = 6) {
        return detections.filter(({ box }) => !(
            (box[0] < x1 + margin && x1 > 0) ||
            (box[1] < y1 + margin && y1 > 0) ||
            (box[2] > x2 - margin && x2 < width) ||
            (box[3] > y2 - margin && y2 < height)
        ));
    }

    function iou(a, b) {
        const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
        const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
        if (w <= 0 || h <= 0) return 0;
        const inter = w * h;
        const area = box => (box[2] - box[0]) * (box[3] - box[1]);
        return inter / Math.max(area(a) + area(b) - inter, 1e-9);
    }

    function headRegion(box) {
        const size = Math.min(box[2] - box[0], box[3] - box[1]);
        return [box[0], box[1], box[2], box[1] + size];
    }

    function headNms(detections, headIou = HEAD_IOU, bodyIou = BODY_IOU) {
        const keep = [];
        for (const d of [...detections].sort((a, b) => b.score - a.score)) {
            const head = headRegion(d.box);
            const duplicate = keep.some(k =>
                iou(head, k.head) > headIou || iou(d.box, k.detection.box) > bodyIou);
            if (!duplicate) keep.push({ head, detection: d });
        }
        return keep.map(k => k.detection);
    }

    function components(count, linked) {
        const labels = new Array(count).fill(-1);
        for (let start = 0; start < count; start++) {
            if (labels[start] >= 0) continue;
            labels[start] = start;
            const stack = [start];
            while (stack.length) {
                const current = stack.pop();
                for (let j = 0; j < count; j++) {
                    if (labels[j] < 0 && linked(current, j)) {
                        labels[j] = start;
                        stack.push(j);
                    }
                }
            }
        }
        return labels;
    }

    /** Map von Gruppennummer zu den Indizes der Mitglieder. */
    function groupByLabel(labels) {
        const groups = new Map();
        labels.forEach((label, i) => groups.set(label, [...(groups.get(label) || []), i]));
        return groups;
    }

    /** Liefert für jede Box, ob sie zur Gruppe auf der Bühne gehört. */
    function findStageGroup(boxes, width, height,
        maxDistance = GROUP_DISTANCE, minContact = GROUP_CONTACT) {
        const n = boxes.length;
        if (n === 0) return [];

        const median = quantile(boxes.map(b => b[3] - b[1]), 0.5);
        const people = boxes.map(b => ({
            x: (b[0] + b[2]) / 2,
            y: b[1],
            size: Math.min(Math.max(b[3] - b[1], 0.6 * median), 1.6 * median)
        }));
        const distance = people.map(p => people.map(q =>
            Math.hypot(p.x - q.x, p.y - q.y) / ((p.size + q.size) / 2)));
        const linked = distance.map(row => row.map(d => d < maxDistance));
        const common = (i, j) => linked[i].reduce((sum, l, k) => sum + (l && linked[j][k]), 0);
        const labels = components(n, (i, j) => linked[i][j] && common(i, j) > 2);

        const groups = groupByLabel(labels);
        const weight = people.map(p => Math.exp(
            -(((p.x / width - 0.5) / 0.3) ** 2 + ((p.y / height - 0.6) / 0.2) ** 2)));
        let stageLabel = null;
        let best = -1;
        for (const [label, members] of groups) {
            const sum = members.reduce((total, i) => total + weight[i], 0);
            if (sum > best) [best, stageLabel] = [sum, label];
        }

        const stage = labels.map(label => label === stageLabel);
        groups.delete(stageLabel);
        let changed = true;
        while (changed) {
            changed = false;
            for (const [label, members] of groups) {
                let contacts = 0;
                for (const i of members) {
                    for (let j = 0; j < n; j++) contacts += linked[i][j] && stage[j];
                }
                if (contacts > 0 && contacts >= minContact * members.length) {
                    members.forEach(i => { stage[i] = true; });
                    groups.delete(label);
                    changed = true;
                }
            }
        }

        // Wer allein oder zu zweit abseits steht, kommt zur näheren Seite
        const rest = [...groupByLabel(
            components(n, (i, j) => linked[i][j] && !stage[i] && !stage[j])).values()]
            .filter(members => !stage[members[0]]);
        const isLoner = members => members.length <= LONER_GROUP;
        const core = stage.flatMap((s, i) => s ? [i] : []);
        const audience = rest.filter(members => !isLoner(members)).flat();
        const gap = (from, to) => Math.min(
            ...from.flatMap(i => to.map(j => distance[i][j])), Infinity);
        for (const members of rest.filter(isLoner)) {
            if (gap(members, core) < Math.min(LONER_DISTANCE, gap(members, audience))) {
                members.forEach(i => { stage[i] = true; });
            }
        }
        return stage;
    }

    /**
     * Findet alle Personen auf einem Foto.
     *
     * predict([x1, y1, x2, y2], eingabegröße) erkennt Personen in einem Ausschnitt
     * und liefert Detektionen in Ausschnitt-Koordinaten (Promise).
     */
    async function detectPeople(width, height, predict, confidence, onProgress = () => {}) {
        onProgress(0, null);
        const overview = await predict([0, 0, width, height], OVERVIEW_SIZE);
        const person = estimatePersonHeight(overview) || height / 12;
        const tile = Math.max(MIN_TILE, round(TILE_HEIGHTS * person));
        if (tile >= Math.max(width, height)) {
            return headNms(overview.filter(d => d.score >= confidence));
        }

        const overlap = round(tile * OVERLAP_HEIGHTS / TILE_HEIGHTS);
        const tiles = tileGrid(width, height, tile, overlap);
        let done = 0;
        onProgress(done, tiles.length);
        const found = await Promise.all(tiles.map(async area => {
            const detections = (await predict(area, TILE_INPUT_SIZE))
                .filter(d => d.score >= confidence)
                .map(({ box, score }) => ({
                    box: [box[0] + area[0], box[1] + area[1], box[2] + area[0], box[3] + area[1]],
                    score
                }));
            onProgress(++done, tiles.length);
            return dropCutBoxes(detections, area, width, height);
        }));
        return headNms(found.flat());
    }

    /**
     * Teilt erkannte Personen in Bühne und Publikum auf.
     *
     * Braucht keinen neuen Detektorlauf, solange ``detections`` auch die schwachen
     * Treffer ab GROUPING_CONFIDENCE enthält.
     */
    function splitStage(detections, width, height, confidence, maxDistance = GROUP_DISTANCE) {
        const usable = detections.filter(
            d => d.score >= Math.min(confidence, GROUPING_CONFIDENCE));
        const onStage = findStageGroup(usable.map(d => d.box), width, height, maxDistance);
        const sure = usable
            .map((d, i) => ({ ...d, onStage: onStage[i] }))
            .filter(d => d.score >= confidence);
        return {
            stage: sure.filter(d => d.onStage),
            audience: sure.filter(d => !d.onStage)
        };
    }

    return {
        GROUP_DISTANCE, GROUPING_CONFIDENCE, estimatePersonHeight, tileGrid, dropCutBoxes, iou,
        headNms, findStageGroup, detectPeople, splitStage
    };
})();

if (typeof module !== 'undefined') module.exports = Orchestra;
