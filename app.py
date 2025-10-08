from flask import Flask, render_template, request, redirect, url_for
import os
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import imagehash
from PIL import Image
from pathlib import Path
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB max file size

# Specify the directory where your original videos are saved
ORIGINAL_VIDEOS_DIR = 'path/to/your/original/videos'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

class VideoDeduplicator:
    def __init__(self, similarity_threshold: float = 0.95, frame_sample_rate: int = 30):
        self.similarity_threshold = similarity_threshold
        self.frame_sample_rate = frame_sample_rate

    def extract_features(self, video_path: str) -> np.ndarray:
        cap = cv2.VideoCapture(video_path)
        frames_features = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % self.frame_sample_rate == 0:
                frame = cv2.resize(frame, (224, 224))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                features = gray.flatten() / 255.0
                frames_features.append(features)

            frame_count += 1

        cap.release()

        if not frames_features:
            raise ValueError(f"No frames could be extracted from {video_path}")

        return np.mean(frames_features, axis=0)

    def compare_resolutions(self, video1: str, video2: str) -> bool:
        cap1 = cv2.VideoCapture(video1)
        cap2 = cv2.VideoCapture(video2)

        resolution1 = (cap1.get(cv2.CAP_PROP_FRAME_WIDTH), cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        resolution2 = (cap2.get(cv2.CAP_PROP_FRAME_WIDTH), cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))

        cap1.release()
        cap2.release()

        return resolution1 == resolution2

    def calculate_hash_difference(self, video1: str, video2: str) -> int:
        cap1 = cv2.VideoCapture(video1)
        cap2 = cv2.VideoCapture(video2)

        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if ret1 and ret2:
            image1 = Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
            image2 = Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))

            hash1 = imagehash.average_hash(image1)
            hash2 = imagehash.average_hash(image2)

            cap1.release()
            cap2.release()

            return hash1 - hash2

        cap1.release()
        cap2.release()

        return None

    def compare_durations(self, video1: str, video2: str) -> bool:
        cap1 = cv2.VideoCapture(video1)
        cap2 = cv2.VideoCapture(video2)

        duration1 = cap1.get(cv2.CAP_PROP_FRAME_COUNT) / cap1.get(cv2.CAP_PROP_FPS)
        duration2 = cap2.get(cv2.CAP_PROP_FRAME_COUNT) / cap2.get(cv2.CAP_PROP_FPS)

        cap1.release()
        cap2.release()

        return abs(duration1 - duration2)

    def compare_all_videos(self, video_paths: List[str]) -> List[Tuple[str, str, float, bool, int, float]]:
        features_dict = {}
        for video_path in video_paths:
            try:
                print(f"Processing: {Path(video_path).name}")
                features = self.extract_features(video_path)
                features_dict[video_path] = features
            except Exception as e:
                print(f"Error processing {video_path}: {str(e)}")
                continue

        all_comparisons = []
        processed_pairs = set()

        for i, (video1, features1) in enumerate(features_dict.items()):
            for video2, features2 in list(features_dict.items())[i+1:]:
                if (video1, video2) in processed_pairs:
                    continue

                similarity = cosine_similarity(
                    features1.reshape(1, -1),
                    features2.reshape(1, -1)
                )[0][0]

                resolution_match = self.compare_resolutions(video1, video2)
                hash_diff = self.calculate_hash_difference(video1, video2)
                duration_diff = self.compare_durations(video1, video2)

                all_comparisons.append((video1, video2, similarity, resolution_match, hash_diff, duration_diff))
                processed_pairs.add((video1, video2))
                processed_pairs.add((video2, video1))

        return sorted(all_comparisons, key=lambda x: x[2], reverse=True)

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'files[]' not in request.files:
            print("No files[] in request")
            return redirect(request.url)

        files = request.files.getlist('files[]')
        print("Files received:", files)

        # Save uploaded files
        saved_files = []
        for file in files:
            if file and file.filename:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                print("Saving file to:", filepath)
                file.save(filepath)
                saved_files.append(filepath)

        if len(saved_files) < 2:
            print("At least two videos are required for comparison.")
            return render_template('upload.html', error="Please upload at least two videos for comparison.")

        print("Processing saved files:", saved_files)
        deduplicator = VideoDeduplicator(
            similarity_threshold=0.95,
            frame_sample_rate=30
        )
        results = deduplicator.compare_all_videos(saved_files)
        print("Results:", results)

        # Prepare results for display
        display_results = [{
            'video1': os.path.basename(video1),
            'video2': os.path.basename(video2),
            'similarity': similarity,
            'is_duplicate': similarity >= deduplicator.similarity_threshold,
            'resolution_match': resolution_match,
            'hash_diff': hash_diff,
            'duration_diff': duration_diff,
            'filepath1': video1,
            'filepath2': video2
        } for video1, video2, similarity, resolution_match, hash_diff, duration_diff in results]

        print("Display Results:", display_results)
        return render_template('results.html', results=display_results)

    return render_template('upload.html')

@app.route('/delete', methods=['POST'])
def delete_file():
    filepath = request.form.get('filepath')
    if filepath:
        try:
            # Permanently delete the file from the OS
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"Permanently deleted file: {filepath}")

            # Also attempt to delete from original videos directory
            original_filepath = os.path.join(ORIGINAL_VIDEOS_DIR, os.path.basename(filepath))
            if os.path.exists(original_filepath):
                os.remove(original_filepath)
                print(f"Permanently deleted file from original directory: {original_filepath}")

            return redirect(url_for('upload_file'))
        except Exception as e:
            print(f"Error deleting file: {filepath}, {str(e)}")
            return redirect(url_for('upload_file', error="An error occurred while deleting the file."))
    return redirect(url_for('upload_file', error="File not found."))

if __name__ == '__main__':
    app.run(debug=True)
