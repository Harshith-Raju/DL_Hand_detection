import cv2
import os
import numpy as np
from hand_detector import HandDetector

# Create directories
BASE_DIR = "gesture_data"
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR)

# Create gesture directories for basic gestures
basic_gestures = {
    0: "fist",
    1: "open_palm", 
    2: "peace",
    3: "thumbs_up",
    4: "thumbs_down"
}

for gesture_id in basic_gestures.keys():
    gesture_dir = os.path.join(BASE_DIR, str(gesture_id))
    if not os.path.exists(gesture_dir):
        os.makedirs(gesture_dir)

def quick_collect():
    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=2)
    
    current_gesture = 0
    samples_per_gesture = 30  # Reduced for quick testing
    
    print("🎯 QUICK DATA COLLECTION")
    print("Collecting 30 samples each for 5 basic gestures")
    print("Controls:")
    print("0: fist, 1: open_palm, 2: peace, 3: thumbs_up, 4: thumbs_down")
    print("SPACE: save sample, n: next gesture, q: quit")
    
    sample_counts = {gesture_id: 0 for gesture_id in basic_gestures.keys()}
    
    while True:
        success, img = cap.read()
        if not success:
            continue
            
        img = cv2.flip(img, 1)
        img = detector.find_hands(img)
        landmarks_data = detector.get_all_hands_landmarks(img)
        
        # Display info
        gesture_name = basic_gestures[current_gesture]
        current_count = sample_counts[current_gesture]
        
        cv2.putText(img, f"Gesture: {gesture_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, f"Samples: {current_count}/{samples_per_gesture}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, "Press SPACE to save, 'n' for next, 'q' to quit", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Progress bar
        bar_width = 400
        bar_height = 20
        progress = current_count / samples_per_gesture
        cv2.rectangle(img, (50, 130), (50 + bar_width, 130 + bar_height), (50, 50, 50), -1)
        cv2.rectangle(img, (50, 130), (50 + int(bar_width * progress), 130 + bar_height), (0, 255, 0), -1)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Change gesture with number keys
        if ord('0') <= key <= ord('4'):
            current_gesture = key - ord('0')
            print(f"Changed to: {basic_gestures[current_gesture]}")
        
        # Save sample when spacebar pressed
        elif key == ord(' '):
            if landmarks_data:
                landmarks_array = np.array(landmarks_data, dtype=object)
                save_path = os.path.join(BASE_DIR, str(current_gesture), 
                                       f"{sample_counts[current_gesture]}.npy")
                np.save(save_path, landmarks_array)
                sample_counts[current_gesture] += 1
                print(f"Saved sample {sample_counts[current_gesture]} for {gesture_name}")
                
                # Auto-switch when enough samples collected
                if sample_counts[current_gesture] >= samples_per_gesture:
                    print(f"✓ Completed {gesture_name}")
                    # Find next incomplete gesture
                    for gid in basic_gestures.keys():
                        if sample_counts[gid] < samples_per_gesture:
                            current_gesture = gid
                            break
                    else:
                        print("🎉 All gestures completed!")
                        break
        
        # Next gesture
        elif key == ord('n'):
            for gid in basic_gestures.keys():
                if sample_counts[gid] < samples_per_gesture:
                    current_gesture = gid
                    break
            print(f"Changed to: {basic_gestures[current_gesture]}")
        
        # Quit
        elif key == ord('q'):
            break
        
        cv2.imshow("Quick Data Collection", img)
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n📊 Data Collection Summary:")
    total_samples = 0
    for gid, count in sample_counts.items():
        print(f"  {basic_gestures[gid]}: {count} samples")
        total_samples += count
    print(f"Total samples: {total_samples}")

if __name__ == "__main__":
    quick_collect()