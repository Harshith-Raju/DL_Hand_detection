import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import cv2

class GesturePreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def extract_features(self, landmarks_data):
        """Extract meaningful features from hand landmarks"""
        features = []
        
        for hand_data in landmarks_data:
            if len(hand_data) == 0:
                continue
                
            hand_features = []
            landmarks = np.array([[lm[1], lm[2]] for lm in hand_data])  # x, y coordinates
            
            # 1. Relative distances between key points
            wrist = landmarks[0]
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]
            
            # Finger lengths (relative to wrist)
            thumb_length = np.linalg.norm(thumb_tip - wrist)
            index_length = np.linalg.norm(index_tip - wrist)
            middle_length = np.linalg.norm(middle_tip - wrist)
            ring_length = np.linalg.norm(ring_tip - wrist)
            pinky_length = np.linalg.norm(pinky_tip - wrist)
            
            # Finger tip distances
            thumb_index_dist = np.linalg.norm(thumb_tip - index_tip)
            index_middle_dist = np.linalg.norm(index_tip - middle_tip)
            middle_ring_dist = np.linalg.norm(middle_tip - ring_tip)
            ring_pinky_dist = np.linalg.norm(ring_tip - pinky_tip)
            
            # Palm features
            palm_width = np.linalg.norm(landmarks[5] - landmarks[17])
            palm_height = np.linalg.norm(landmarks[0] - landmarks[9])
            
            hand_features.extend([
                thumb_length, index_length, middle_length, ring_length, pinky_length,
                thumb_index_dist, index_middle_dist, middle_ring_dist, ring_pinky_dist,
                palm_width, palm_height
            ])
            
            # 2. Angles between fingers
            vectors = [
                thumb_tip - wrist,
                index_tip - wrist, 
                middle_tip - wrist,
                ring_tip - wrist,
                pinky_tip - wrist
            ]
            
            for i in range(len(vectors)):
                for j in range(i+1, len(vectors)):
                    cos_angle = np.dot(vectors[i], vectors[j]) / (
                        np.linalg.norm(vectors[i]) * np.linalg.norm(vectors[j]) + 1e-8)
                    angle = np.arccos(np.clip(cos_angle, -1, 1))
                    hand_features.append(angle)
            
            features.extend(hand_features)
        
        # Pad features if less than 2 hands detected
        expected_features = 11 * 2 + 10 * 2  # Basic features for 2 hands
        if len(features) < expected_features:
            features.extend([0] * (expected_features - len(features)))
        elif len(features) > expected_features:
            features = features[:expected_features]
            
        return np.array(features)
    
    def check_dataset_balance(self, data_dir):
        """Check if dataset is balanced and has enough samples"""
        gesture_counts = {}
        
        for gesture_id in os.listdir(data_dir):
            gesture_dir = os.path.join(data_dir, gesture_id)
            if not os.path.isdir(gesture_dir):
                continue
                
            samples = [f for f in os.listdir(gesture_dir) if f.endswith('.npy')]
            gesture_counts[int(gesture_id)] = len(samples)
        
        return gesture_counts
    
    def load_and_preprocess_data(self, data_dir, min_samples_per_class=2):
        """Load data with minimum sample requirement"""
        X = []
        y = []
        
        gesture_counts = self.check_dataset_balance(data_dir)
        print("📊 Dataset Summary:")
        for gesture_id, count in sorted(gesture_counts.items()):
            print(f"  Gesture {gesture_id}: {count} samples")
        
        # Filter gestures with enough samples
        valid_gestures = [gid for gid, count in gesture_counts.items() if count >= min_samples_per_class]
        
        if len(valid_gestures) < 2:
            print(f"❌ Need at least 2 gestures with {min_samples_per_class}+ samples each")
            print("Please collect more data using: python modules/quick_data_collection.py")
            return np.array([]), np.array([])
        
        print(f"✅ Using {len(valid_gestures)} gestures with sufficient samples")
        
        for gesture_id in valid_gestures:
            gesture_dir = os.path.join(data_dir, str(gesture_id))
            
            sample_count = 0
            for sample_file in os.listdir(gesture_dir):
                if sample_file.endswith('.npy'):
                    sample_path = os.path.join(gesture_dir, sample_file)
                    landmarks_data = np.load(sample_path, allow_pickle=True)
                    
                    features = self.extract_features(landmarks_data)
                    X.append(features)
                    y.append(gesture_id)
                    sample_count += 1
            
            print(f"  Loaded {sample_count} samples for gesture {gesture_id}")
        
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def prepare_data(self, data_dir, test_size=0.2, val_size=0.2, min_samples_per_class=2):
        """Prepare data with safety checks"""
        X, y = self.load_and_preprocess_data(data_dir, min_samples_per_class)
        
        if len(X) == 0:
            return None, None, None, None, None, None, None
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"📈 Final dataset: {len(X)} total samples, {len(self.label_encoder.classes_)} classes")
        
        # Adjust test_size if we have very few samples
        if len(X) < 20:
            test_size = 0.1  # Use smaller test set
            val_size = 0.1
        
        try:
            # Split data with stratification
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
            )
            
            val_ratio = val_size / (1 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
            )
            
        except ValueError as e:
            print(f"⚠️  Warning: {e}")
            print("Using simple split without stratification...")
            
            # Fallback: simple split without stratification
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42
            )
            
            val_ratio = val_size / (1 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=42
            )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✅ Data split successful:")
        print(f"   Training: {X_train_scaled.shape[0]} samples")
        print(f"   Validation: {X_val_scaled.shape[0]} samples") 
        print(f"   Test: {X_test_scaled.shape[0]} samples")
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train, y_val, y_test, self.label_encoder.classes_)
    
    def save_preprocessor(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'label_encoder': self.label_encoder
            }, f)
    
    def load_preprocessor(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.label_encoder = data['label_encoder']

if __name__ == "__main__":
    preprocessor = GesturePreprocessor()
    result = preprocessor.prepare_data("gesture_data")
    
    if result[0] is not None:
        X_train, X_val, X_test, y_train, y_val, y_test, classes = result
        
        print(f"\n🎯 Training set: {X_train.shape}, {y_train.shape}")
        print(f"🎯 Validation set: {X_val.shape}, {y_val.shape}")
        print(f"🎯 Test set: {X_test.shape}, {y_test.shape}")
        print(f"🎯 Classes: {classes}")
        
        # Save preprocessor
        preprocessor.save_preprocessor("preprocessor.pkl")
        print("✅ Preprocessor saved!")
    else:
        print("❌ Data preprocessing failed. Please collect more data.")