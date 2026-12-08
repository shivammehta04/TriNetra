from flask import Flask, render_template, request, jsonify
import base64
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
import threading

# Import the processing function from HeartRateDetect
from os import path
import sys
sys.path.append(path.join(path.dirname(__file__), 'Heart Rate Detection'))
import HeartRateDetect as hrd

app = Flask(__name__)

# Simple in-memory state to share last result
state = {'heart_rate': None, 'alert': None}
state_lock = threading.Lock()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    data = request.json.get('image')
    if not data:
        return jsonify({'error': 'no image'}), 400
    # data is data URL like 'data:image/jpeg;base64,/9j/4AAQ...'
    header, encoded = data.split(',', 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(BytesIO(img_bytes)).convert('RGB')
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    try:
        result = hrd.process_frame(frame, visualize=False)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    with state_lock:
        state['heart_rate'] = result.get('heart_rate')
        state['alert'] = result.get('alert')
        state['signals'] = result.get('signals', {})

    return jsonify({'heart_rate': state['heart_rate'], 'alert': state['alert'], 'signals': state.get('signals', {})})

@app.route('/status')
def status():
    with state_lock:
        return jsonify(state)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
