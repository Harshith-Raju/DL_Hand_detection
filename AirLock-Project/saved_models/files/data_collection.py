import cv2
import os
import numpy as np
from hand_detector import HandDetector

# Create directories
BASE_DIR = "gesture_data"
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR)

# Define gestures (single and dual hand)
GESTURES = {
    0: "fist",
    1: "open_palm", 
    2: "peace",
    3: "thumbs_up",
    4: "thumbs_down",
    5: "ok_sign",
    6: "rock",
    7: "call_me",
    8: "live_long",
    9: "fist_fist",        # Both hands fist
    10: "palm_palm",       # Both hands open palm
    11: "peace_peace",     # Both hands peace
    12: "fist_palm",       # Left fist, right palm
    13: "palm_fist",       # Left palm, right fist
    14: "fist_peace",      # Left fist, right peace
    15: "peace_fist"       # Left peace, right fist
}

# Create gesture directories
for gesture_id in GESTURES.keys():
    gesture_dir = os.path.join(BASE_DIR, str(gesture_id))
    if not os.path.exists(gesture_dir):
        os.makedirs(gesture_dir)

def collect_data():
    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=2)
    
    current_gesture = 0
    sample_count = 0
    total_samples =30 # per gesture
    
    print("=== Data Collection Instructions ===")
    print("Press 0-9 for single hand gestures")
    print("Press a-p for dual hand gestures")
    print("Press 'n' for next gesture")
    print("Press 'q' to quit")
    print("Current gesture: ", GESTURES[current_gesture])
    
    while True:
        success, img = cap.read()
        if not success:
            continue
            
        img = detector.find_hands(img)
        landmarks_data = detector.get_all_hands_landmarks(img)
        
        # Display instructions
        cv2.putText(img, f"Gesture: {GESTURES[current_gesture]}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, f"Samples: {sample_count}/{total_samples}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, "Press 'n' for next gesture, 'q' to quit", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Change gesture with number keys
        if ord('0') <= key <= ord('9'):
            current_gesture = key - ord('0')
            sample_count = 0
            print(f"Changed to: {GESTURES[current_gesture]}")
        
        # Dual hand gestures (a-p)
        elif ord('a') <= key <= ord('p'):
            current_gesture = key - ord('a') + 9
            sample_count = 0
            print(f"Changed to: {GESTURES[current_gesture]}")
        
        # Save sample when spacebar pressed
        elif key == ord(' '):
            if landmarks_data:
                # Save landmarks as numpy array
                landmarks_array = np.array(landmarks_data, dtype=object)
                save_path = os.path.join(BASE_DIR, str(current_gesture), 
                                       f"{sample_count}.npy")
                np.save(save_path, landmarks_array)
                sample_count += 1
                print(f"Saved sample {sample_count} for {GESTURES[current_gesture]}")
        
        # Next gesture
        elif key == ord('n'):
            current_gesture = (current_gesture + 1) % len(GESTURES)
            sample_count = 0
            print(f"Changed to: {GESTURES[current_gesture]}")
        
        # Quit
        elif key == ord('q'):
            break
        
        cv2.imshow("Data Collection", img)
    
    cap.release()
    cv2.destroyAllWindows()
    print("Data collection completed!")

if __name__ == "__main__":
    collect_data()