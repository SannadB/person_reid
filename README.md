# Person Re-Identification System

A robust **multi-modal person re-identification system** that combines **body appearance**, **face recognition**, **pose estimation**, and **temporal tracking** for accurate person matching across camera views and time.

## 🚀 Features

- **Multi-Modal ReID**: Combines body embeddings (ResNet50), face encodings (face_recognition), and pose landmarks (MediaPipe)
- **YOLOv8 Tracking**: Real-time person detection and tracking with track ID persistence
- **Adaptive Matching**: Dynamic weighting based on feature availability and quality
- **SQLite Database**: Stores person profiles with embeddings and metadata
- **Quality-Aware Processing**: Face quality assessment for reliable matching
- **Real-time Visualization**: Live video processing with detailed annotations

## 📊 Architecture

```
Input Video → YOLOv8 Detection/Tracking → Multi-Modal Feature Extraction 
    ↓
[Body Embeds] [Face Encodings] [Pose Landmarks] → Adaptive Similarity Matching
    ↓
SQLite Database → Person Re-Identification → Annotated Output
```

## 🛠️ Quick Start

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd person-reid-system
pip install -r requirements.txt
```

### 2. Download Models
```bash
# YOLOv8 model will auto-download on first run
# All other models (ResNet50, face_recognition, MediaPipe) auto-download
```

### 3. Run Demo
```bash
python main.py
```

Place your `video.mp4` in the root directory. Output saved as `output.mp4`.

## ⚙️ Configuration

```python
# Adjustable thresholds in PersonReIDSystem.__init__()
self.reid_threshold = 0.50      # Overall matching threshold
self.face_threshold = 0.55      # Face similarity threshold  
self.body_threshold = 0.45      # Body embedding threshold
self.pose_threshold = 0.50      # Pose similarity threshold
self.face_quality_threshold = 30 # Minimum face quality for extraction
```

## 🔧 Usage

### Basic Usage
```python
from person_reid import PersonReIDSystem

# Initialize system
reid = PersonReIDSystem(yolo_model='yolov8n.pt', db_path='my_database.db')

# Process video
reid.run_on_video('input.mp4', 'output.mp4')

# View statistics
reid.get_person_statistics()
```

## 🗄️ Database Schema

### `persons` Table
| Column | Type | Description |
|--------|------|-------------|
| `id` | INTEGER | Auto-increment ID |
| `person_uuid` | TEXT | Unique person identifier |
| `first_seen` | TIMESTAMP | First appearance |
| `last_seen` | TIMESTAMP | Last appearance |
| `appearance_count` | INTEGER | Total sightings |
| `high_quality_face_count` | INTEGER | HQ face detections |

### `embeddings` Table
| Column | Type | Description |
|--------|------|-------------|
| `person_uuid` | TEXT | Foreign key to persons |
| `body_embedding` | BLOB | ResNet50 body features |
| `face_encoding` | BLOB | Face recognition encoding |
| `pose_landmarks` | BLOB | MediaPipe pose landmarks |
| `face_quality` | REAL | Face detection quality score |

## 🎯 Matching Algorithm

### Adaptive Weighted Fusion
1. **Feature Extraction**: Body + Face + Pose for each detection
2. **Quality Assessment**: Face quality scoring (size, position, clarity)
3. **Dynamic Weighting**:
   - **High Quality Face**: Face=70%, Body=20%, Pose=10%
   - **Low Quality Face**: Face=55%, Body=30%, Pose=15%
   - **No Face**: Body=65%, Pose=35%
4. **Top-K Aggregation**: Average of best 5 historical matches
5. **Threshold Adaptation**: Stricter thresholds for high-confidence faces

### Similarity Metrics
- **Body**: Cosine similarity (ResNet50 embeddings)
- **Face**: Euclidean distance (face_recognition encodings)
- **Pose**: Weighted Euclidean (upper body emphasis)

## 🖼️ Output Visualization

- **Green Box**: Re-identified person
- **Orange Box**: New person
- **Labels**: `PERSON_XXXX (Match: 0.XX)` + track ID + face quality
- **Frame Counter**: Processing progress

