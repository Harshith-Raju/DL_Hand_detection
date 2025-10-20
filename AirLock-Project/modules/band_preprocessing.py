import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import cv2

class BandDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def extract_band_features(self, landmarks_data):
        """Extract features specifically optimized for band gestures"""
        features = []
        
        # Band-specific feature extraction
        for hand_data in landmarks_data:
            if len(hand_data) == 0:
                continue
                
            hand_features = []
            landmarks = np.array([[lm[1], lm[2]] for lm in hand_data])  # x, y coordinates
            
            # 1. Hand geometry features for music gestures
            wrist = landmarks[0]
            finger_tips = [landmarks[4], landmarks[8], landmarks[12], landmarks[16], landmarks[20]]
            finger_bases = [landmarks[2], landmarks[6], landmarks[10], landmarks[14], landmarks[18]]
            
            # Finger extension ratios (important for gestures like peace, thumbs up)
            extension_ratios = []
            for tip, base in zip(finger_tips, finger_bases):
                tip_to_wrist = np.linalg.norm(tip - wrist)
                base_to_wrist = np.linalg.norm(base - wrist)
                extension_ratio = tip_to_wrist / (base_to_wrist + 1e-8)
                extension_ratios.append(extension_ratio)
            
            hand_features.extend(extension_ratios)
            
            # 2. Hand openness (palm vs fist)
            palm_center = np.mean(landmarks[[0, 5, 9, 13, 17]], axis=0)
            tips_to_center = [np.linalg.norm(tip - palm_center) for tip in finger_tips]
            hand_openness = np.mean(tips_to_center)
            hand_features.append(hand_openness)
            
            # 3. Thumb position (for thumbs up/down)
            thumb_tip = landmarks[4]
            thumb_ip = landmarks[3]
            thumb_mcp = landmarks[2]
            thumb_angle = self.calculate_angle(thumb_tip, thumb_ip, thumb_mcp)
            hand_features.append(thumb_angle)
            
            # 4. Index-middle separation (for peace sign)
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            index_middle_sep = np.linalg.norm(index_tip - middle_tip)
            hand_features.append(index_middle_sep)
            
            # 5. Palm orientation
            palm_points = landmarks[[0, 1, 5, 9, 13, 17]]
            palm_vector = landmarks[5] - landmarks[17]  # Palm width vector
            palm_orientation = np.arctan2(palm_vector[1], palm_vector[0])
            hand_features.append(palm_orientation)
            
            # 6. Hand compactness (for fist detection)
            hand_contour = landmarks.reshape(-1, 1, 2).astype(np.float32)
            area = cv2.contourArea(hand_contour)
            hull = cv2.convexHull(hand_contour)
            hull_area = cv2.contourArea(hull)
            compactness = area / (hull_area + 1e-8)
            hand_features.append(compactness)
            
            features.extend(hand_features)
        
        # Dual-hand specific features
        if len(landmarks_data) == 2:
            # Inter-hand relationships
            hand1_center = np.mean([np.mean([[lm[1], lm[2]] for lm in landmarks_data[0]], axis=0)])
            hand2_center = np.mean([np.mean([[lm[1], lm[2]] for lm in landmarks_data[1]], axis=0)])
            
            # Distance between hands
            hand_distance = np.linalg.norm(hand1_center - hand2_center)
            features.append(hand_distance)
            
            # Relative hand sizes
            hand1_size = self.calculate_hand_size(landmarks_data[0])
            hand2_size = self.calculate_hand_size(landmarks_data[1])
            size_ratio = hand1_size / (hand2_size + 1e-8)
            features.append(size_ratio)
        else:
            # Pad for single hand
            features.extend([0, 0])
        
        # Ensure consistent feature size
        expected_features = 15 * 2 + 2  # 15 features per hand + 2 dual-hand features
        if len(features) < expected_features:
            features.extend([0] * (expected_features - len(features)))
        elif len(features) > expected_features:
            features = features[:expected_features]
            
        return np.array(features)
    
    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        angle = np.arccos(np.clip(cosine_angle, -1, 1))
        return angle
    
    def calculate_hand_size(self, hand_data):
        """Calculate hand size from landmarks"""
        landmarks = np.array([[lm[1], lm[2]] for lm in hand_data])
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        width = np.max(x_coords) - np.min(x_coords)
        height = np.max(y_coords) - np.min(y_coords)
        return np.sqrt(width**2 + height**2)
    
    def check_band_dataset(self, data_dir):
        """Check band dataset balance and quality"""
        gesture_counts = {}
        gesture_names = {
            0: "fist", 1: "open_palm", 2: "peace", 3: "thumbs_up", 4: "thumbs_down",
            5: "ok_sign", 6: "rock", 7: "call_me", 8: "fist_fist", 9: "fist_palm",
            10: "palm_fist", 11: "peace_peace", 12: "fist_peace", 13: "peace_fist",
            14: "thumbs_fist", 15: "fist_thumbs"
        }
        
        for gesture_id in os.listdir(data_dir):
            gesture_dir = os.path.join(data_dir, gesture_id)
            if not os.path.isdir(gesture_dir):
                continue
                
            samples = [f for f in os.listdir(gesture_dir) if f.endswith('.npy')]
            gesture_counts[int(gesture_id)] = len(samples)
        
        print("🥁 BAND DATASET SUMMARY:")
        print("="*50)
        total_samples = 0
        for gesture_id, count in sorted(gesture_counts.items()):
            gesture_name = gesture_names.get(gesture_id, f"unknown_{gesture_id}")
            print(f"  {gesture_name:15}: {count:3} samples")
            total_samples += count
        
        print("="*50)
        print(f"Total gestures: {len(gesture_counts)}")
        print(f"Total samples: {total_samples}")
        
        return gesture_counts
    
    def load_band_data(self, data_dir, min_samples_per_class=20):
        """Load band gesture data with quality checks"""
        X = []
        y = []
        
        gesture_counts = self.check_band_dataset(data_dir)
        
        # Filter gestures with enough samples
        valid_gestures = [gid for gid, count in gesture_counts.items() if count >= min_samples_per_class]
        
        if len(valid_gestures) < 8:
            print(f"❌ Need at least 8 gestures with {min_samples_per_class}+ samples each")
            print("Please collect more band gesture data")
            return np.array([]), np.array([])
        
        print(f"✅ Using {len(valid_gestures)} gestures with sufficient samples")
        
        gesture_names = {
            0: "fist", 1: "open_palm", 2: "peace", 3: "thumbs_up", 4: "thumbs_down",
            5: "ok_sign", 6: "rock", 7: "call_me", 8: "fist_fist", 9: "fist_palm",
            10: "palm_fist", 11: "peace_peace", 12: "fist_peace", 13: "peace_fist",
            14: "thumbs_fist", 15: "fist_thumbs"
        }
        
        for gesture_id in valid_gestures:
            gesture_dir = os.path.join(data_dir, str(gesture_id))
            gesture_name = gesture_names.get(gesture_id, f"gesture_{gesture_id}")
            
            sample_count = 0
            for sample_file in os.listdir(gesture_dir):
                if sample_file.endswith('.npy'):
                    sample_path = os.path.join(gesture_dir, sample_file)
                    landmarks_data = np.load(sample_path, allow_pickle=True)
                    
                    features = self.extract_band_features(landmarks_data)
                    X.append(features)
                    y.append(gesture_id)
                    sample_count += 1
            
            print(f"  Loaded {sample_count} samples for {gesture_name}")
        
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def prepare_band_data(self, data_dir, test_size=0.2, val_size=0.2):
        """Prepare band data for training"""
        X, y = self.load_band_data(data_dir)
        
        if len(X) == 0:
            return None, None, None, None, None, None, None
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"📈 Final band dataset: {len(X)} total samples, {len(self.label_encoder.classes_)} classes")
        
        # Adjust splits for smaller datasets
        if len(X) < 100:
            test_size = 0.15
            val_size = 0.15
        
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
            print(f"⚠️  Using simple split: {e}")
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
        
        print("✅ Band data split successful:")
        print(f"   Training: {X_train_scaled.shape[0]} samples")
        print(f"   Validation: {X_val_scaled.shape[0]} samples") 
        print(f"   Test: {X_test_scaled.shape[0]} samples")
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train, y_val, y_test, self.label_encoder.classes_)
    
    def save_preprocessor(self, filepath):
        """Save the preprocessor for later use"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'label_encoder': self.label_encoder
            }, f)
        print(f"✅ Band preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load a saved preprocessor"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.label_encoder = data['label_encoder']
        print(f"✅ Band preprocessor loaded from {filepath}")

if __name__ == "__main__":
    preprocessor = BandDataPreprocessor()
    result = preprocessor.prepare_band_data("band_gesture_data")
    
    if result[0] is not None:
        X_train, X_val, X_test, y_train, y_val, y_test, classes = result
        
        print(f"\n🎯 Training set: {X_train.shape}, {y_train.shape}")
        print(f"🎯 Validation set: {X_val.shape}, {y_val.shape}")
        print(f"🎯 Test set: {X_test.shape}, {y_test.shape}")
        print(f"🎯 Classes: {classes}")
        
        # Save preprocessor
        preprocessor.save_preprocessor("band_preprocessor.pkl")
        print("✅ Band preprocessing completed!")
    else:
        print("❌ Band data preprocessing failed.")