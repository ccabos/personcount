#!/usr/bin/env python3
"""
Flask API Backend for YOLO Person Counter
Provides REST API endpoints for person detection in images.
"""

import base64
import io
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image
from werkzeug.utils import secure_filename

from orchestra import GROUP_DISTANCE
from person_counter import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MODEL,
    STRATEGIES,
    PersonCounter,
)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}

# Global model cache
_model_cache = {}


VALID_MODELS = {
    'yolo26n.pt': ('YOLO26 Nano', 'Schnellstes Modell'),
    'yolo26s.pt': ('YOLO26 Small', 'Schnell mit guter Genauigkeit'),
    'yolo26m.pt': ('YOLO26 Medium', 'Empfohlen für Orchester'),
    'yolo26l.pt': ('YOLO26 Large', 'Groß, langsamer'),
    'yolo26x.pt': ('YOLO26 XLarge', 'Größtes Modell, am langsamsten'),
    'yolov8n.pt': ('YOLOv8 Nano', 'Ältere Generation'),
    'yolov8s.pt': ('YOLOv8 Small', 'Ältere Generation'),
    'yolov8m.pt': ('YOLOv8 Medium', 'Ältere Generation'),
    'yolov8l.pt': ('YOLOv8 Large', 'Ältere Generation'),
    'yolov8x.pt': ('YOLOv8 XLarge', 'Ältere Generation'),
}


def parse_options(source) -> dict:
    """Read the counting options from query args or a JSON body."""
    def flag(name: str, default: bool) -> bool:
        return str(source.get(name, default)).lower() == 'true'

    model_name = source.get('model', DEFAULT_MODEL)
    if model_name not in VALID_MODELS:
        raise ValueError(f'Invalid model. Choose from: {list(VALID_MODELS)}')
    strategy = source.get('strategy') or ('sahi' if flag('sahi', False) else 'orchestra')
    if strategy not in STRATEGIES:
        raise ValueError(f'Invalid strategy. Choose from: {list(STRATEGIES)}')

    return {
        'model_name': model_name,
        'confidence': float(source.get('confidence', DEFAULT_CONFIDENCE)),
        'strategy': strategy,
        'stage_only': flag('stage_only', True),
        'stage_distance': float(source.get('stage_distance', GROUP_DISTANCE)),
        'slice_size': int(source.get('slice_size', 640)),
        'slice_overlap': float(source.get('slice_overlap', 0.2)),
    }


def get_model(
    model_name: str = DEFAULT_MODEL,
    confidence: float = DEFAULT_CONFIDENCE,
    strategy: str = 'orchestra',
    stage_only: bool = True,
    stage_distance: float = GROUP_DISTANCE,
    slice_size: int = 640,
    slice_overlap: float = 0.2,
) -> PersonCounter:
    """Get or create a cached PersonCounter instance."""
    cache_key = (
        f"{model_name}_{confidence}_{strategy}_stage={stage_only}"
        f"_{stage_distance}_slice={slice_size}_overlap={slice_overlap}"
    )
    if cache_key not in _model_cache:
        _model_cache[cache_key] = PersonCounter(
            model_name=model_name,
            confidence=confidence,
            strategy=strategy,
            stage_only=stage_only,
            stage_distance=stage_distance,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=slice_overlap,
            overlap_width_ratio=slice_overlap,
        )
    return _model_cache[cache_key]


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(image: np.ndarray) -> str:
    """Convert OpenCV image to base64 string."""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def base64_to_image(base64_string: str) -> np.ndarray:
    """Convert base64 string to OpenCV image."""
    # Remove data URL prefix if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]

    image_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def build_response(counter, result: dict, image_path: str, options: dict, annotate: bool) -> dict:
    """Build the JSON response, reusing the detections for the annotated image."""
    response = {
        'success': True,
        'person_count': result['person_count'],
        'stage_count': result['stage_count'],
        'audience_count': result['audience_count'],
        'detections': [
            {'id': i, 'confidence': conf, 'bbox': bbox}
            for i, (conf, bbox) in enumerate(
                zip(result['confidences'], result['bounding_boxes']), 1
            )
        ],
        'model': options['model_name'],
        'strategy': options['strategy'],
        'sahi': {
            'enabled': True,
            'slice_size': options['slice_size'],
            'slice_overlap': options['slice_overlap'],
        } if options['strategy'] == 'sahi' else {'enabled': False},
        'confidence_threshold': options['confidence'],
    }
    if annotate:
        annotated = counter.visualize_result(image_path, result=result)
        response['annotated_image'] = 'data:image/jpeg;base64,' + image_to_base64(annotated)
    return response


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'models_loaded': list(_model_cache.keys())
    })


@app.route('/api/models', methods=['GET'])
def list_models():
    """List available YOLO models."""
    return jsonify({
        'models': [
            {'id': key, 'name': name, 'description': description}
            for key, (name, description) in VALID_MODELS.items()
        ]
    })


@app.route('/api/detect', methods=['POST'])
def detect_persons():
    """
    Detect persons in an uploaded image.

    Accepts:
        - multipart/form-data with 'image' file
        - JSON with 'image' as base64 string

    Query params:
        - model: YOLO model name (default: yolo26m.pt)
        - confidence: minimum confidence threshold (default: 0.15)
        - annotate: whether to return annotated image (default: true)
        - strategy: orchestra (default), full or sahi
        - stage_only: count only people on stage (default: true)
        - stage_distance: max. distance between neighbours in person heights
        - sahi: shorthand for strategy=sahi (default: false)
        - slice_size: tile size for SAHI in pixels (default: 640)
        - slice_overlap: tile overlap ratio for SAHI (default: 0.2)
    """
    # Get parameters
    annotate = request.args.get('annotate', 'true').lower() == 'true'
    try:
        options = parse_options(request.args)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    # Get image from request
    temp_path = None
    try:
        if request.content_type and 'multipart/form-data' in request.content_type:
            # Handle file upload
            if 'image' not in request.files:
                return jsonify({'error': 'No image file provided'}), 400

            file = request.files['image']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400

            if not allowed_file(file.filename):
                return jsonify({'error': f'Invalid file type. Allowed: {ALLOWED_EXTENSIONS}'}), 400

            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                file.save(tmp.name)
                temp_path = tmp.name

        elif request.is_json:
            # Handle base64 image
            data = request.get_json()
            if 'image' not in data:
                return jsonify({'error': 'No image data provided'}), 400

            # Convert base64 to image and save
            img = base64_to_image(data['image'])
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                cv2.imwrite(tmp.name, img)
                temp_path = tmp.name
        else:
            return jsonify({'error': 'Invalid content type. Use multipart/form-data or application/json'}), 400

        # Get model and run detection
        counter = get_model(**options)
        result = counter.count_persons(temp_path, save_output=False)

        return jsonify(build_response(counter, result, temp_path, options, annotate))

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        # Cleanup temp file
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.route('/api/detect/url', methods=['POST'])
def detect_from_url():
    """
    Detect persons in an image from URL.

    JSON body:
        - url: URL of the image
        - model: YOLO model name (optional)
        - confidence, strategy, stage_only, stage_distance: see /api/detect
    """
    import urllib.request

    data = request.get_json()
    if not data or 'url' not in data:
        return jsonify({'error': 'No URL provided'}), 400

    try:
        options = parse_options(data)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    temp_path = None
    try:
        # Download image
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            urllib.request.urlretrieve(data['url'], tmp.name)
            temp_path = tmp.name

        # Run detection
        counter = get_model(**options)
        result = counter.count_persons(temp_path, save_output=False)

        return jsonify(build_response(counter, result, temp_path, options, True))

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.route('/')
def index():
    """Redirect to API documentation."""
    return jsonify({
        'name': 'YOLO Person Counter API',
        'version': '1.0.0',
        'endpoints': {
            'GET /api/health': 'Health check',
            'GET /api/models': 'List available models',
            'POST /api/detect': 'Detect persons in uploaded image',
            'POST /api/detect/url': 'Detect persons in image from URL'
        }
    })


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='YOLO Person Counter API Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to listen on')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--preload', help='Preload a model (e.g., yolo26m.pt)')

    args = parser.parse_args()

    # Preload model if specified
    if args.preload:
        print(f"Preloading model: {args.preload}")
        get_model(args.preload)

    print(f"Starting server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
