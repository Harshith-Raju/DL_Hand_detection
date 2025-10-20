import cv2
import os
import numpy as np
from hand_detector import HandDetector

def collect_band_gestures():
    """Collect training data specifically for virtual band gestures"""
    BASE_DIR = "band_gesture_data"
    if not os.path.exists(BASE_DIR):
        os.makedirs(BASE_DIR)
    
    # Band-specific gestures (single hand)
    band_gestures = {
        0: "fist",           # 👊 - Kick drum / C note
        1: "open_palm",      # ✋ - Snare drum / D note  
        2: "peace",          # ✌️ - Hi-hat / E note
        3: "thumbs_up",      # 👍 - Crash cymbal / F note
        4: "thumbs_down",    # 👎 - Tom drum / G note
        5: "ok_sign",        # 👌 - Special effect
        6: "rock",           # 🤘 - Guitar power chord
        7: "call_me",        # 🤙 - Synth effect
    }
    
    # Dual-hand combinations (for patterns)
    dual_gestures = {
        8: "fist_fist",      # 👊👊 - Basic drum beat
        9: "fist_palm",      # 👊✋ - Drum + snare pattern
        10: "palm_fist",     # ✋👊 - Snare + kick pattern  
        11: "peace_peace",   # ✌️✌️ - Hi-hat pattern
        12: "fist_peace",    # 👊✌️ - Kick + hi-hat
        13: "peace_fist",    # ✌️👊 - Hi-hat + kick
        14: "thumbs_fist",   # 👍👊 - Crash + kick
        15: "fist_thumbs",   # 👊👍 - Kick + crash
    }
    
    # Create gesture directories
    all_gestures = {**band_gestures, **dual_gestures}
    for gesture_id in all_gestures.keys():
        gesture_dir = os.path.join(BASE_DIR, str(gesture_id))
        if not os.path.exists(gesture_dir):
            os.makedirs(gesture_dir)
    
    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=2)
    
    current_gesture = 0
    samples_per_gesture = 50
    
    print("🥁 VIRTUAL BAND GESTURE TRAINING")
    print("Collect data for single and dual-hand band gestures")
    print("\nSINGLE HAND GESTURES:")
    for i in range(8):
        print(f"  {i}: {band_gestures[i]}")
    print("\nDUAL HAND GESTURES:")  
    for i in range(8, 16):
        print(f"  {i}: {dual_gestures[i]}")
    print("\nControls: 0-15 to select, SPACE to save, 'q' to quit")
    
    sample_counts = {gesture_id: 0 for gesture_id in all_gestures.keys()}
    
    while True:
        success, img = cap.read()
        if not success:
            continue
            
        img = cv2.flip(img, 1)
        img = detector.find_hands(img)
        
        gesture_name = all_gestures[current_gesture]
        current_count = sample_counts[current_gesture]
        
        cv2.putText(img, f"Gesture: {gesture_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, f"Samples: {current_count}/{samples_per_gesture}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, "Press 0-15 to change, SPACE to save", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Change gesture
        if ord('0') <= key <= ord('9'):
            current_gesture = key - ord('0')
        elif ord('a') <= key <= ord('f'):
            current_gesture = key - ord('a') + 10
        
        # Save sample
        elif key == ord(' '):
            landmarks_data = detector.get_all_hands_landmarks(img)
            if landmarks_data:
                landmarks_array = np.array(landmarks_data, dtype=object)
                save_path = os.path.join(BASE_DIR, str(current_gesture), 
                                       f"{sample_counts[current_gesture]}.npy")
                np.save(save_path, landmarks_array)
                sample_counts[current_gesture] += 1
                print(f"Saved {gesture_name} sample {sample_counts[current_gesture]}")
        
        # Quit
        elif key == ord('q'):
            break
        
        cv2.imshow("Band Gesture Training", img)
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n📊 Band Gesture Collection Complete!")
    for gid, count in sample_counts.items():
        print(f"  {all_gestures[gid]}: {count} samples")

if __name__ == "__main__":
    collect_band_gestures()