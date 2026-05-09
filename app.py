import os
import json
import cv2
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory, send_file
import io
import base64
from PIL import Image

from tracker import run_pipeline
from zone_config import save_zones, load_zones

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'input'
app.config['OUTPUT_FOLDER'] = 'output'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('config', exist_ok=True)

ZONE_COLORS_RGB = [
    [79, 152, 163], [163, 121, 80], [79, 163, 100],
    [163, 79, 130], [100, 100, 200], [200, 100, 100]
]

def extract_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not ret:
        return None, 0, 0
    return frame, w, h

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], 'video.mp4')
    file.save(video_path)
    
    # Extract first frame
    frame_bgr, w, h = extract_first_frame(video_path)
    if frame_bgr is None:
        return jsonify({'error': 'Failed to read video'}), 500
        
    # Convert to base64
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    return jsonify({
        'message': 'Video uploaded successfully',
        'width': w,
        'height': h,
        'frame_data': f'data:image/jpeg;base64,{img_str}'
    })

@app.route('/save_zones', methods=['POST'])
def save_zones_api():
    data = request.json
    zones_data = data.get('zones', [])
    
    if not zones_data:
        return jsonify({'error': 'No zones provided'}), 400
        
    zone_configs = []
    for i, zone in enumerate(zones_data):
        zone_configs.append({
            "id": i,
            "name": zone.get('name', f"Zone {i+1}"),
            "color": ZONE_COLORS_RGB[i % len(ZONE_COLORS_RGB)],
            "polygon": zone.get('polygon', [])
        })
        
    save_zones(zone_configs)
    return jsonify({'message': f'Saved {len(zone_configs)} zones successfully'})

@app.route('/process', methods=['POST'])
def process_video():
    if not os.path.exists("input/video.mp4"):
        return jsonify({'error': 'Video not found'}), 400
    if not os.path.exists("config/zones.json"):
        return jsonify({'error': 'Zones not configured'}), 400
        
    try:
        # Run pipeline
        result = run_pipeline()
        return jsonify({'message': 'Processing complete', 'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/results_data')
def get_results_data():
    summary_path = os.path.join(app.config['OUTPUT_FOLDER'], 'zone_summary.json')
    if not os.path.exists(summary_path):
        return jsonify({'error': 'Results not found'}), 404
        
    with open(summary_path, 'r') as f:
        summary = json.load(f)
        
    # Read frame log to get time series data
    frame_log_path = os.path.join(app.config['OUTPUT_FOLDER'], 'frame_log.csv')
    time_series = []
    zone_names = [k for k in summary.keys() if k != "_meta"]
    
    if os.path.exists(frame_log_path):
        df = pd.read_csv(frame_log_path)
        for i, z_name in enumerate(zone_names):
            # The key in frame_df is zone_{id}_occupancy
            zone_id = summary[z_name]["zone_id"]
            col = f'zone_{zone_id}_occupancy'
            if col in df.columns:
                time_series.append({
                    'name': z_name,
                    'x': df['timestamp_sec'].tolist(),
                    'y': df[col].tolist()
                })
                
    # Get current zones from config to ensure color/id mapping is correct
    current_zones = load_zones()
    
    return jsonify({
        'summary': summary,
        'time_series': time_series,
        'zones': current_zones
    })

@app.route('/output/<path:filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
