import cv2
import numpy as np
import pickle
import joblib
from hand_detector import HandDetector
from data_preprocessing import GesturePreprocessor
from gesture_model import AdvancedGestureModel
from collections import deque
import threading
import time

class GestureRecognizer:
    def __init__(self, model_path='saved_models', preprocessor_path='preprocessor.pkl'):
        # Initialize components
        self.detector = HandDetector(max_hands=2)
        self.preprocessor = GesturePreprocessor()
        self.preprocessor.load_preprocessor(preprocessor_path)
        
        # Load trained model
        self.model = AdvancedGestureModel(input_shape=(84,), num_classes=16)
        self.model.load_models(model_path)
        
        # Temporal smoothing
        self.prediction_buffer = deque(maxlen=5)  # Store last 5 predictions
        self.confidence_threshold = 0.85
        self.stable_count_threshold = 3
        
        # Current state
        self.current_gesture = None
        self.current_confidence = 0.0
        self.gesture_history = []
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
    
    def smooth_prediction(self, current_pred, current_confidence):
        """Apply temporal smoothing to predictions"""
        if current_confidence < self.confidence_threshold:
            return self.current_gesture, self.current_confidence
        
        self.prediction_buffer.append(current_pred)
        
        # Check if we have enough predictions
        if len(self.prediction_buffer) < self.prediction_buffer.maxlen:
            return current_pred, current_confidence
        
        # Find most common prediction in buffer
        buffer_array = np.array(self.prediction_buffer)
        unique, counts = np.unique(buffer_array, return_counts=True)
        most_common = unique[np.argmax(counts)]
        confidence = np.max(counts) / len(self.prediction_buffer)
        
        # Only update if stable
        if confidence >= 0.6:  # At least 60% agreement in buffer
            return most_common, confidence
        
        return self.current_gesture, self.current_confidence
    
    def recognize_gesture(self, img):
        """Main gesture recognition function"""
        # Update FPS
        self.frame_count += 1
        if self.frame_count % 30 == 0:
            self.fps = 30 / (time.time() - self.start_time)
            self.start_time = time.time()
        
        # Detect hands
        img_with_hands = self.detector.find_hands(img)
        landmarks_data = self.detector.get_all_hands_landmarks(img)
        
        gesture_id = None
        confidence = 0.0
        
        if landmarks_data:
            # Extract features
            features = self.preprocessor.extract_features(landmarks_data)
            features_scaled = self.preprocessor.scaler.transform([features])
            
            # Get prediction
            prediction = self.model.predict_ensemble(features_scaled)[0]
            gesture_id = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Apply smoothing
            gesture_id, confidence = self.smooth_prediction(gesture_id, confidence)
            
            # Update current gesture
            if confidence >= self.confidence_threshold:
                self.current_gesture = gesture_id
                self.current_confidence = confidence
                self.gesture_history.append(gesture_id)
        
        return img_with_hands, gesture_id, confidence, landmarks_data
    
    def get_gesture_name(self, gesture_id):
        """Convert gesture ID to name"""
        gesture_names = {
            0: "fist", 1: "open_palm", 2: "peace", 3: "thumbs_up",
            4: "thumbs_down", 5: "ok_sign", 6: "rock", 7: "call_me",
            8: "live_long", 9: "fist_fist", 10: "palm_palm", 
            11: "peace_peace", 12: "fist_palm", 13: "palm_fist",
            14: "fist_peace", 15: "peace_fist"
        }
        return gesture_names.get(gesture_id, "unknown")
    
    def draw_gesture_info(self, img, gesture_id, confidence, landmarks_data):
        """Draw gesture information on image"""
        h, w, c = img.shape
        
        # Draw gesture name and confidence
        if gesture_id is not None and confidence >= self.confidence_threshold:
            gesture_name = self.get_gesture_name(gesture_id)
            text = f"{gesture_name} ({confidence:.2f})"
            color = (0, 255, 0)  # Green
        else:
            text = "No gesture detected"
            color = (0, 0, 255)  # Red
        
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, color, 2)
        
        # Draw FPS
        cv2.putText(img, f"FPS: {self.fps:.1f}", (w - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw hand count
        hand_count = len(landmarks_data) if landmarks_data else 0
        cv2.putText(img, f"Hands: {hand_count}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw confidence bar
        if gesture_id is not None:
            bar_width = 200
            bar_height = 20
            confidence_width = int(bar_width * confidence)
            
            cv2.rectangle(img, (10, h - 40), (10 + bar_width, h - 20), 
                         (50, 50, 50), -1)
            cv2.rectangle(img, (10, h - 40), (10 + confidence_width, h - 20), 
                         (0, 255, 0), -1)
            cv2.putText(img, "Confidence", (10, h - 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return img

def test_real_time_recognition():
    """Test the real-time gesture recognition"""
    recognizer = GestureRecognizer()
    cap = cv2.VideoCapture(0)
    
    print("Starting real-time gesture recognition...")
    print("Press 'q' to quit")
    
    while True:
        success, img = cap.read()
        if not success:
            continue
        
        # Flip image for mirror effect
        img = cv2.flip(img, 1)
        
        # Recognize gesture
        img_with_hands, gesture_id, confidence, landmarks_data = recognizer.recognize_gesture(img)
        
        # Draw information
        img_with_info = recognizer.draw_gesture_info(img_with_hands, gesture_id, confidence, landmarks_data)
        
        # Display
        cv2.imshow("Gesture Recognition", img_with_info)
        
        # Print gesture info in console (for debugging)
        if gesture_id is not None and confidence >= recognizer.confidence_threshold:
            gesture_name = recognizer.get_gesture_name(gesture_id)
            print(f"Detected: {gesture_name} (Confidence: {confidence:.3f})")
        
        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_real_time_recognition()