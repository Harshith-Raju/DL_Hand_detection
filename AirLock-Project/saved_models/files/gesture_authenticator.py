import cv2
import numpy as np
import json
import hashlib
import time
from gesture_recognizer import GestureRecognizer
from hand_detector import HandDetector

class GestureAuthenticator:
    def __init__(self, database_file="user_database.json"):
        self.database_file = database_file
        self.recognizer = GestureRecognizer()
        self.detector = HandDetector(max_hands=2)
        self.load_database()
        
    def load_database(self):
        """Load user database from file"""
        try:
            with open(self.database_file, 'r') as f:
                self.database = json.load(f)
        except FileNotFoundError:
            self.database = {}
            self.save_database()
    
    def save_database(self):
        """Save user database to file"""
        with open(self.database_file, 'w') as f:
            json.dump(self.database, f, indent=4)
    
    def create_hand_signature(self, landmarks_data):
        """Create unique hand signature from landmarks"""
        if not landmarks_data:
            return None
            
        signature_data = []
        for hand in landmarks_data:
            hand_features = []
            for landmark in hand:
                hand_features.extend([landmark[1], landmark[2]])  # x, y coordinates
            
            # Calculate hand geometry ratios
            if len(hand) >= 21:
                # Palm width to height ratio
                palm_width = np.linalg.norm(np.array(hand[5][1:]) - np.array(hand[17][1:]))
                palm_height = np.linalg.norm(np.array(hand[0][1:]) - np.array(hand[9][1:]))
                palm_ratio = palm_width / (palm_height + 1e-8)
                hand_features.append(palm_ratio)
                
                # Finger length ratios
                thumb_len = np.linalg.norm(np.array(hand[4][1:]) - np.array(hand[2][1:]))
                index_len = np.linalg.norm(np.array(hand[8][1:]) - np.array(hand[6][1:]))
                finger_ratio = thumb_len / (index_len + 1e-8)
                hand_features.append(finger_ratio)
            
            signature_data.extend(hand_features)
        
        # Create hash signature
        signature_str = ','.join(f"{x:.4f}" for x in signature_data)
        signature_hash = hashlib.sha256(signature_str.encode()).hexdigest()
        
        return signature_hash
    
    def register_user(self, username, password_sequence):
        """Register new user with gesture password"""
        print(f"Registering user: {username}")
        print("Please perform your gesture password sequence...")
        
        cap = cv2.VideoCapture(0)
        recorded_sequence = []
        hand_signatures = []
        
        sequence_step = 0
        max_steps = len(password_sequence)
        
        while sequence_step < max_steps:
            ret, frame = cap.read()
            if not ret:
                continue
                
            frame = cv2.flip(frame, 1)
            
            # Detect hands and gestures
            frame_with_hands, gesture_id, confidence, landmarks_data = self.recognizer.recognize_gesture(frame)
            
            # Display instructions
            current_gesture = password_sequence[sequence_step]
            cv2.putText(frame_with_hands, f"Step {sequence_step+1}/{max_steps}: {current_gesture}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame_with_hands, "Press SPACE when ready", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('User Registration', frame_with_hands)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space bar to capture gesture
                if gesture_id is not None and confidence > 0.8:
                    gesture_name = self.recognizer.get_gesture_name(gesture_id)
                    if gesture_name == current_gesture:
                        # Record gesture and hand signature
                        recorded_sequence.append(gesture_name)
                        hand_signature = self.create_hand_signature(landmarks_data)
                        if hand_signature:
                            hand_signatures.append(hand_signature)
                        
                        sequence_step += 1
                        print(f"Recorded: {gesture_name}")
                    else:
                        print(f"Wrong gesture. Expected {current_gesture}, got {gesture_name}")
                else:
                    print("No confident gesture detected")
            
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if len(recorded_sequence) == max_steps:
            # Save user data
            self.database[username] = {
                'password_sequence': recorded_sequence,
                'hand_signatures': hand_signatures,
                'registration_date': time.time()
            }
            self.save_database()
            print(f"User {username} registered successfully!")
            return True
        else:
            print("Registration failed")
            return False
    
    def authenticate_user(self, username):
        """Authenticate user with gesture password"""
        if username not in self.database:
            print("User not found")
            return False
        
        user_data = self.database[username]
        expected_sequence = user_data['password_sequence']
        expected_signatures = user_data['hand_signatures']
        
        print(f"Authenticating user: {username}")
        print("Please perform your gesture password sequence...")
        
        cap = cv2.VideoCapture(0)
        input_sequence = []
        input_signatures = []
        
        sequence_step = 0
        max_steps = len(expected_sequence)
        authentication_score = 0
        
        while sequence_step < max_steps:
            ret, frame = cap.read()
            if not ret:
                continue
                
            frame = cv2.flip(frame, 1)
            
            # Detect hands and gestures
            frame_with_hands, gesture_id, confidence, landmarks_data = self.recognizer.recognize_gesture(frame)
            
            # Display instructions
            cv2.putText(frame_with_hands, f"Step {sequence_step+1}/{max_steps}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame_with_hands, f"Expected: {expected_sequence[sequence_step]}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('User Authentication', frame_with_hands)
            
            # Auto-detect when gesture matches
            if gesture_id is not None and confidence > 0.85:
                gesture_name = self.recognizer.get_gesture_name(gesture_id)
                if gesture_name == expected_sequence[sequence_step]:
                    # Verify hand signature
                    current_signature = self.create_hand_signature(landmarks_data)
                    if current_signature:
                        signature_match = self.compare_signatures(
                            current_signature, expected_signatures[sequence_step]
                        )
                        
                        if signature_match:
                            input_sequence.append(gesture_name)
                            input_signatures.append(current_signature)
                            sequence_step += 1
                            authentication_score += 1
                            print(f"✓ Correct gesture: {gesture_name}")
                        else:
                            print("✗ Hand signature mismatch!")
                    else:
                        print("✗ Could not extract hand signature")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Calculate final score
        sequence_match = input_sequence == expected_sequence
        final_score = authentication_score / max_steps
        
        print(f"Authentication score: {final_score:.2f}")
        
        if final_score >= 0.8:  # 80% threshold
            print("✓ Authentication SUCCESSFUL!")
            return True
        else:
            print("✗ Authentication FAILED!")
            return False
    
    def compare_signatures(self, sig1, sig2, threshold=0.9):
        """Compare two hand signatures"""
        # Simple hash comparison for now
        # In practice, you might want more sophisticated comparison
        return sig1 == sig2
    
    def list_users(self):
        """List all registered users"""
        print("Registered Users:")
        for username, data in self.database.items():
            sequence = ' → '.join(data['password_sequence'])
            print(f"  {username}: {sequence}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Gesture Authentication System')
    parser.add_argument('--setup', action='store_true', help='Setup new user')
    parser.add_argument('--login', type=str, help='Login with username')
    parser.add_argument('--list', action='store_true', help='List all users')
    
    args = parser.parse_args()
    
    auth = GestureAuthenticator()
    
    if args.setup:
        username = input("Enter username: ")
        print("Available gestures: fist, open_palm, peace, thumbs_up, thumbs_down, ok_sign, rock, call_me, live_long")
        print("Dual hand: fist_fist, palm_palm, peace_peace, fist_palm, palm_fist, fist_peace, peace_fist")
        
        sequence = input("Enter gesture sequence (comma-separated): ").split(',')
        sequence = [gesture.strip() for gesture in sequence]
        
        auth.register_user(username, sequence)
    
    elif args.login:
        auth.authenticate_user(args.login)
    
    elif args.list:
        auth.list_users()
    
    else:
        print("Use --setup to register, --login USERNAME to authenticate, or --list to see users")

if __name__ == "__main__":
    main()