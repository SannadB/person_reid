import cv2
import numpy as np
from ultralytics import YOLO
import torch
import torchvision.transforms as T
from torchvision.models import resnet50
import face_recognition
import sqlite3
from datetime import datetime
import pickle
from scipy.spatial.distance import cosine
from collections import defaultdict, deque
import mediapipe as mp

class PersonReIDSystem:
    def __init__(self, yolo_model='yolov8n.pt', db_path='person_reid.db'):
        
        self.yolo = YOLO(yolo_model)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.reid_model = resnet50(pretrained=True)
        self.reid_model.fc = torch.nn.Identity()
        self.reid_model = self.reid_model.to(self.device)
        self.reid_model.eval()
        
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=0.5
        )
        
        # Database setup
        self.db_path = db_path
        self.setup_database()
        
        self.tracked_persons = {}
        self.person_id_counter = 0
        self.track_history = defaultdict(lambda: deque(maxlen=50))
        
        self.reid_threshold = 0.50  
        self.face_threshold = 0.55  
        self.body_threshold = 0.45  
        self.pose_threshold = 0.50  
        
        self.face_quality_threshold = 30 
        
        self.min_face_quality_for_priority = 40  
        self.face_mismatch_reject_threshold = 0.40
        
        self.min_frames_for_confirmation = 10
        
    def setup_database(self):

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        c.execute('''CREATE TABLE IF NOT EXISTS persons
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      person_uuid TEXT UNIQUE,
                      first_seen TIMESTAMP,
                      last_seen TIMESTAMP,
                      appearance_count INTEGER,
                      high_quality_face_count INTEGER)''')
        
        c.execute('''CREATE TABLE IF NOT EXISTS embeddings
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      person_uuid TEXT,
                      body_embedding BLOB,
                      face_encoding BLOB,
                      pose_landmarks BLOB,
                      timestamp TIMESTAMP,
                      confidence_score REAL,
                      face_quality REAL,
                      FOREIGN KEY (person_uuid) REFERENCES persons(person_uuid))''')
        
        c.execute('''CREATE INDEX IF NOT EXISTS idx_person_uuid 
                     ON embeddings(person_uuid)''')
        c.execute('''CREATE INDEX IF NOT EXISTS idx_timestamp 
                     ON embeddings(timestamp DESC)''')
        
        conn.commit()
        conn.close()
        
    def extract_body_embedding(self, person_crop):
        if person_crop.size == 0 or person_crop.shape[0] < 20 or person_crop.shape[1] < 20:
            return None
            
        try:
            img_tensor = self.transform(person_crop).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.reid_model(img_tensor)
            
            emb_np = embedding.cpu().numpy().flatten()
            emb_np = emb_np / (np.linalg.norm(emb_np) + 1e-8)
            
            return emb_np
        except Exception as e:
            print(f"Error extracting body embedding: {e}")
            return None
    
    def extract_face_encoding(self, person_crop):
        """Extract face encoding with enhanced quality assessment - FIXED VERSION"""
        try:
            # Increase resolution for better face detection
            h, w = person_crop.shape[:2]
            if h < 100 or w < 100:
                scale = max(100 / h, 100 / w)
                person_crop = cv2.resize(person_crop, None, fx=scale, fy=scale)
            
            rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            
            # Use CNN model for better accuracy
            face_locations = face_recognition.face_locations(rgb_crop, model='cnn')
            
            if len(face_locations) > 0:
                # Calculate face quality based on size and position
                top, right, bottom, left = face_locations[0]
                face_height = bottom - top
                face_width = right - left
                face_area = face_height * face_width
                total_area = rgb_crop.shape[0] * rgb_crop.shape[1]
                face_ratio = face_area / total_area
                
                # Face should be reasonably large and well-positioned
                face_quality = min(100, face_ratio * 500)
                
                # FIXED: Extract encoding and return it even if quality is low
                # Let the matching logic decide how to weight it
                face_encodings = face_recognition.face_encodings(
                    rgb_crop, 
                    face_locations,
                    num_jitters=10  # More jitters for robustness
                )
                
                if len(face_encodings) > 0:
                    # Return the encoding regardless of quality threshold
                    # The quality score will be used for weighting in matching
                    return face_encodings[0], face_quality
            
        except Exception as e:
            print(f"Error extracting face encoding: {e}")
            import traceback
            traceback.print_exc()
        
        return None, 0.0
    
    def extract_pose_landmarks(self, person_crop):
        try:
            rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_crop)
            
            if results.pose_landmarks:
                landmarks = []
                for landmark in results.pose_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
                
                landmarks = np.array(landmarks)
                # Normalize by removing average position (pose-invariant features)
                landmarks_reshape = landmarks.reshape(-1, 4)
                landmarks_reshape[:, :3] -= landmarks_reshape[:, :3].mean(axis=0)
                
                return landmarks_reshape.flatten()
        except Exception as e:
            print(f"Error extracting pose landmarks: {e}")
        
        return None
    
    def compare_embeddings(self, emb1, emb2):
        if emb1 is None or emb2 is None:
            return 0.0
        similarity = 1 - cosine(emb1, emb2)
        return max(0.0, similarity)
    
    def compare_faces(self, face1, face2):
        if face1 is None or face2 is None:
            return 0.0
        
        distance = np.linalg.norm(face1 - face2)
        similarity = max(0, 1 - (distance / 0.6))  # 0.6 is typical threshold
        return similarity
    
    def compare_poses(self, pose1, pose2):
        if pose1 is None or pose2 is None:
            return 0.0
        
        upper_body_weight = 1.5
        pose1_reshape = pose1.reshape(-1, 4)
        pose2_reshape = pose2.reshape(-1, 4)
        
        upper_diff = np.linalg.norm(pose1_reshape[:12, :3] - pose2_reshape[:12, :3])
        lower_diff = np.linalg.norm(pose1_reshape[12:, :3] - pose2_reshape[12:, :3])
        
        weighted_diff = (upper_diff * upper_body_weight + lower_diff) / (upper_body_weight + 1)
        similarity = 1 / (1 + weighted_diff)
        
        return similarity
    
    def find_matching_person(self, body_emb, face_enc, face_quality, pose_land, debug=False):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        c.execute('''SELECT DISTINCT person_uuid FROM embeddings 
                     ORDER BY timestamp DESC LIMIT 200''')
        recent_persons = c.fetchall()
        
        if debug:
            print(f"\n  Matching against {len(recent_persons)} persons in DB")
            print(f"  Current features: Body={body_emb is not None}, Face={face_enc is not None} (Q:{face_quality:.1f}), Pose={pose_land is not None}")
        
        best_match = None
        best_score = 0.0
        match_details = {}
        
        for (person_uuid,) in recent_persons:
            c.execute('''SELECT body_embedding, face_encoding, pose_landmarks, 
                        face_quality, confidence_score
                        FROM embeddings 
                        WHERE person_uuid = ? 
                        ORDER BY timestamp DESC LIMIT 15''', (person_uuid,))
            
            embeddings = c.fetchall()
            
            body_scores = []
            face_scores = []
            pose_scores = []
            weights_list = []
            
            for db_body, db_face, db_pose, db_face_qual, db_conf in embeddings:
                db_body_emb = pickle.loads(db_body) if db_body else None
                db_face_enc = pickle.loads(db_face) if db_face else None
                db_pose_land = pickle.loads(db_pose) if db_pose else None
                
                body_sim = self.compare_embeddings(body_emb, db_body_emb)
                face_sim = self.compare_faces(face_enc, db_face_enc) if face_enc is not None and db_face_enc is not None else 0.0
                pose_sim = self.compare_poses(pose_land, db_pose_land)
                
                body_scores.append(body_sim)
                face_scores.append(face_sim)
                pose_scores.append(pose_sim)
                
                has_good_face = face_enc is not None and db_face_enc is not None and face_quality > self.min_face_quality_for_priority and db_face_qual > self.min_face_quality_for_priority
                has_any_face = face_enc is not None and db_face_enc is not None
                
                if has_good_face:
                    face_weight = 0.70  # Face is most important
                    body_weight = 0.20
                    pose_weight = 0.10
                elif has_any_face:
                    face_weight = 0.55
                    body_weight = 0.30
                    pose_weight = 0.15
                else:
                    face_weight = 0.0
                    body_weight = 0.65
                    pose_weight = 0.35
                
                weights_list.append((body_weight, face_weight, pose_weight))
            
            combined_scores = []
            for i, (b_sim, f_sim, p_sim) in enumerate(zip(body_scores, face_scores, pose_scores)):
                b_w, f_w, p_w = weights_list[i]
                total_weight = b_w + f_w + p_w
                combined = (b_w * b_sim + f_w * f_sim + p_w * p_sim) / total_weight
                combined_scores.append(combined)
            
            top_k_scores = sorted(combined_scores, reverse=True)[:5]
            avg_score = np.mean(top_k_scores) if top_k_scores else 0.0
            
            if len(top_k_scores) >= 3 and min(top_k_scores) > 0.5:
                avg_score *= 1.1

            if face_enc is not None and face_quality > self.min_face_quality_for_priority:
                face_match_avg = np.mean([s for s in face_scores if s > 0]) if any(s > 0 for s in face_scores) else 0
                if face_match_avg > 0 and face_match_avg < self.face_mismatch_reject_threshold:
                    if debug:
                        print(f"  Rejecting {person_uuid}: Face mismatch (avg: {face_match_avg:.3f} < {self.face_mismatch_reject_threshold})")
                    continue 
            
            if avg_score > best_score:
                best_score = avg_score
                best_match = person_uuid
                match_details = {
                    'body_avg': np.mean([s for s in body_scores if s > 0]),
                    'face_avg': np.mean([s for s in face_scores if s > 0]) if any(s > 0 for s in face_scores) else 0,
                    'pose_avg': np.mean([s for s in pose_scores if s > 0]) if any(s > 0 for s in pose_scores) else 0,
                    'num_comparisons': len(embeddings)
                }
        
        if debug and best_match:
            print(f"  Best match: {best_match} with score {best_score:.3f}")
            print(f"  Details: {match_details}")
        
        conn.close()
        
        threshold = self.reid_threshold
        
        if face_enc is not None and face_quality > self.min_face_quality_for_priority:
            threshold = self.reid_threshold + 0.05  # Stricter: 0.55
            if debug:
                print(f"  High-quality face detected - using stricter threshold")
        elif face_enc is not None and face_quality > 30:
            threshold = self.reid_threshold
        else:
            threshold = self.reid_threshold - 0.05
            if debug:
                print(f"  No face detected - using lenient threshold for body matching")
        
        if debug:
            print(f"  Threshold: {threshold:.3f}, Matched: {best_score > threshold}")
        
        if best_score > threshold:
            return best_match, best_score, match_details
        
        return None, 0.0, {}
    
    def save_person_to_db(self, person_uuid, body_emb, face_enc, face_quality, pose_land, 
                          confidence, is_new=False):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        timestamp = datetime.now()
        
        if is_new:
            c.execute('''INSERT INTO persons 
                        (person_uuid, first_seen, last_seen, appearance_count, high_quality_face_count)
                        VALUES (?, ?, ?, 1, ?)''', 
                     (person_uuid, timestamp, timestamp, 1 if face_quality > 70 else 0))
        else:
            face_update = ", high_quality_face_count = high_quality_face_count + 1" if face_quality > 70 else ""
            c.execute(f'''UPDATE persons 
                        SET last_seen = ?, appearance_count = appearance_count + 1{face_update}
                        WHERE person_uuid = ?''', (timestamp, person_uuid))
        
        body_blob = pickle.dumps(body_emb) if body_emb is not None else None
        face_blob = pickle.dumps(face_enc) if face_enc is not None else None
        pose_blob = pickle.dumps(pose_land) if pose_land is not None else None
        
        c.execute('''INSERT INTO embeddings 
                    (person_uuid, body_embedding, face_encoding, pose_landmarks, 
                     timestamp, confidence_score, face_quality)
                    VALUES (?, ?, ?, ?, ?, ?, ?)''',
                 (person_uuid, body_blob, face_blob, pose_blob, timestamp, confidence, face_quality))
        
        conn.commit()
        conn.close()
    
    def process_frame(self, frame):
        results = self.yolo.track(frame, persist=True, classes=[0], verbose=False)
        
        annotated_frame = frame.copy()
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = map(int, box)
                
                # Add padding for better feature extraction
                h, w = frame.shape[:2]
                pad = 10
                y1 = max(0, y1 - pad)
                y2 = min(h, y2 + pad)
                x1 = max(0, x1 - pad)
                x2 = min(w, x2 + pad)
                
                person_crop = frame[y1:y2, x1:x2]
                
                if person_crop.size == 0:
                    continue
                
                body_emb = self.extract_body_embedding(person_crop)
                face_enc, face_quality = self.extract_face_encoding(person_crop)
                pose_land = self.extract_pose_landmarks(person_crop)
                
                if face_enc is not None:
                    print(f"✓ Track {track_id}: Face extracted! Quality: {face_quality:.1f}")
                
                self.track_history[track_id].append({
                    'body': body_emb,
                    'face': face_enc,
                    'face_quality': face_quality,
                    'pose': pose_land
                })
                
                if track_id not in self.tracked_persons:
                    if len(self.track_history[track_id]) < 3:
                        continue
                    
                    print(f"\n=== Attempting to match Track {track_id} ===")
                    matched_uuid, score, details = self.find_matching_person(
                        body_emb, face_enc, face_quality, pose_land, debug=True
                    )
                    
                    if matched_uuid:
                        person_uuid = matched_uuid
                        self.tracked_persons[track_id] = {
                            'uuid': person_uuid,
                            'frames': 1,
                            'is_new': False,
                            'match_score': score,
                            'match_details': details
                        }
                        self.save_person_to_db(person_uuid, body_emb, face_enc, face_quality, 
                                             pose_land, conf, is_new=False)
                        print(f"✓ Re-identified: {person_uuid} (score: {score:.3f})")
                        if details:
                            print(f"  Body: {details.get('body_avg', 0):.3f}, "
                                  f"Face: {details.get('face_avg', 0):.3f}, "
                                  f"Pose: {details.get('pose_avg', 0):.3f}")
                    else:
                        person_uuid = f"PERSON_{self.person_id_counter:04d}"
                        self.person_id_counter += 1
                        self.tracked_persons[track_id] = {
                            'uuid': person_uuid,
                            'frames': 1,
                            'is_new': True,
                            'match_score': 0.0,
                            'match_details': {}
                        }
                        self.save_person_to_db(person_uuid, body_emb, face_enc, face_quality,
                                             pose_land, conf, is_new=True)
                        print(f"★ New person: {person_uuid}")
                else:
                    person_uuid = self.tracked_persons[track_id]['uuid']
                    self.tracked_persons[track_id]['frames'] += 1
                    
                    if (self.tracked_persons[track_id]['frames'] % 20 == 0 or 
                        (face_quality > 70 and self.tracked_persons[track_id]['frames'] % 10 == 0)):
                        self.save_person_to_db(person_uuid, body_emb, face_enc, face_quality,
                                             pose_land, conf, is_new=False)
                
                is_new = self.tracked_persons[track_id]['is_new']
                score = self.tracked_persons[track_id]['match_score']
                
                color = (0, 255, 0) if not is_new else (0, 165, 255)
                thickness = 3 if not is_new else 2
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                
                # Detailed label
                label = f"{person_uuid}"
                if not is_new:
                    label += f" (Match: {score:.2f})"
                label2 = f"Track:{track_id}"
                if face_quality > 0:
                    label2 += f" | Face:{face_quality:.0f}"
                
                (w1, h1), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated_frame, (x1, y1-h1-25), (x1+w1, y1-5), color, -1)
                cv2.putText(annotated_frame, label, (x1, y1-15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(annotated_frame, label2, (x1, y1-2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return annotated_frame
    
    def run_on_video(self, video_path, output_path=None):
        cap = cv2.VideoCapture(video_path)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            processed_frame = self.process_frame(frame)
            
            # Add frame counter
            cv2.putText(processed_frame, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Person ReID System', processed_frame)
            
            if output_path:
                out.write(processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
    
    def get_person_statistics(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        c.execute('''SELECT person_uuid, first_seen, last_seen, appearance_count, 
                    high_quality_face_count
                    FROM persons ORDER BY appearance_count DESC''')
        
        results = c.fetchall()
        
        c.execute('''SELECT person_uuid, COUNT(*) as total, 
                    SUM(CASE WHEN face_encoding IS NOT NULL THEN 1 ELSE 0 END) as with_face
                    FROM embeddings GROUP BY person_uuid''')
        face_stats = {row[0]: (row[1], row[2]) for row in c.fetchall()}
        
        conn.close()
        
        print("\n" + "="*100)
        print("Person Re-Identification Statistics")
        print("="*100)
        print(f"Total unique persons: {len(results)}")
        print("\nTop 15 Most Frequently Seen Persons:")
        print("-"*100)
        print(f"{'UUID':<15} {'First Seen':<20} {'Last Seen':<20} {'Appear':<8} {'HQ Faces':<10} {'Face Data':<15}")
        print("-"*100)
        
        for uuid, first, last, count, hq_face in results[:15]:
            total_emb, with_face = face_stats.get(uuid, (0, 0))
            face_data_str = f"{with_face}/{total_emb}"
            print(f"{uuid:<15} {first:<20} {last:<20} {count:<8} {hq_face:<10} {face_data_str:<15}")
        print("="*100)


if __name__ == "__main__":
    print("Initializing Enhanced Person ReID System...")
    reid_system = PersonReIDSystem(yolo_model='yolov8n.pt')
    
    reid_system.run_on_video('video.mp4', 'output.mp4')
    
    # Show statistics
    reid_system.get_person_statistics()