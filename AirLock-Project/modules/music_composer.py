import pygame
import time
import threading
import numpy as np
from hand_detector import HandDetector
import cv2
import os
import joblib
import pickle

class VirtualBandComposer:
    def __init__(self):
        # Load trained band models
        self.load_band_models()
        
        self.running = False
        
        # Band instruments and sounds
        self.current_mode = "drum_kit"
        self.tempo = 120
        self.volume = 0.7
        
        # Initialize audio
        self.initialize_audio()
        self.sounds = self.load_sound_samples()
        
        # Gesture tracking
        self.left_hand_gesture = None
        self.right_hand_gesture = None
        self.last_gesture_time = 0
        self.gesture_cooldown = 0.4
        
        # Hand detector
        self.detector = HandDetector(max_hands=2)
        
        print("🎸 Virtual Band Composer with Trained Model Loaded!")

    def load_band_models(self):
        """Load the trained band gesture recognition models"""
        try:
            # Load preprocessor
            with open("band_preprocessor.pkl", 'rb') as f:
                preprocessor_data = pickle.load(f)
                self.scaler = preprocessor_data['scaler']
                self.label_encoder = preprocessor_data['label_encoder']
            
            # Load ensemble model
            self.ensemble_model = joblib.load("band_models/ensemble_model.pkl")
            
            # Gesture names mapping
            self.gesture_names = {
                0: "fist", 1: "open_palm", 2: "peace", 3: "thumbs_up", 4: "thumbs_down",
                5: "ok_sign", 6: "rock", 7: "call_me", 8: "fist_fist", 9: "fist_palm",
                10: "palm_fist", 11: "peace_peace", 12: "fist_peace", 13: "peace_fist",
                14: "thumbs_fist", 15: "fist_thumbs"
            }
            
            print("✅ Band models loaded successfully!")
            
        except Exception as e:
            print(f"❌ Failed to load band models: {e}")
            raise

    def extract_band_features(self, landmarks_data):
        """Extract features using the same method as during training"""
        features = []
        
        for hand_data in landmarks_data:
            if len(hand_data) == 0:
                continue
                
            hand_features = []
            landmarks = np.array([[lm[1], lm[2]] for lm in hand_data])
            
            # Finger extension ratios
            wrist = landmarks[0]
            finger_tips = [landmarks[4], landmarks[8], landmarks[12], landmarks[16], landmarks[20]]
            finger_bases = [landmarks[2], landmarks[6], landmarks[10], landmarks[14], landmarks[18]]
            
            extension_ratios = []
            for tip, base in zip(finger_tips, finger_bases):
                tip_to_wrist = np.linalg.norm(tip - wrist)
                base_to_wrist = np.linalg.norm(base - wrist)
                extension_ratio = tip_to_wrist / (base_to_wrist + 1e-8)
                extension_ratios.append(extension_ratio)
            
            hand_features.extend(extension_ratios)
            
            # Hand openness
            palm_center = np.mean(landmarks[[0, 5, 9, 13, 17]], axis=0)
            tips_to_center = [np.linalg.norm(tip - palm_center) for tip in finger_tips]
            hand_openness = np.mean(tips_to_center)
            hand_features.append(hand_openness)
            
            # Thumb position
            thumb_tip = landmarks[4]
            thumb_ip = landmarks[3]
            thumb_mcp = landmarks[2]
            thumb_angle = self.calculate_angle(thumb_tip, thumb_ip, thumb_mcp)
            hand_features.append(thumb_angle)
            
            # Index-middle separation
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            index_middle_sep = np.linalg.norm(index_tip - middle_tip)
            hand_features.append(index_middle_sep)
            
            # Palm orientation
            palm_vector = landmarks[5] - landmarks[17]
            palm_orientation = np.arctan2(palm_vector[1], palm_vector[0])
            hand_features.append(palm_orientation)
            
            # Hand compactness
            hand_contour = landmarks.reshape(-1, 1, 2).astype(np.float32)
            area = cv2.contourArea(hand_contour)
            hull = cv2.convexHull(hand_contour)
            hull_area = cv2.contourArea(hull)
            compactness = area / (hull_area + 1e-8)
            hand_features.append(compactness)
            
            features.extend(hand_features)
        
        # Dual-hand features
        if len(landmarks_data) == 2:
            hand1_center = np.mean([np.mean([[lm[1], lm[2]] for lm in landmarks_data[0]], axis=0)])
            hand2_center = np.mean([np.mean([[lm[1], lm[2]] for lm in landmarks_data[1]], axis=0)])
            hand_distance = np.linalg.norm(hand1_center - hand2_center)
            features.append(hand_distance)
            
            hand1_size = self.calculate_hand_size(landmarks_data[0])
            hand2_size = self.calculate_hand_size(landmarks_data[1])
            size_ratio = hand1_size / (hand2_size + 1e-8)
            features.append(size_ratio)
        else:
            features.extend([0, 0])
        
        # Ensure consistent feature size
        expected_features = 15 * 2 + 2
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

    def initialize_audio(self):
        """Initialize Pygame audio system"""
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.init()
            print("✅ Audio system initialized")
        except Exception as e:
            print(f"❌ Audio initialization failed: {e}")

    def load_sound_samples(self):
        """Load or generate sound samples for the virtual band"""
        sounds = {}
        # Generate all the sounds (same as previous implementation)
        sounds.update(self.generate_drum_sounds())
        sounds.update(self.generate_bass_sounds())
        sounds.update(self.generate_synth_sounds())
        sounds.update(self.generate_chord_sounds())
        
        print(f"✅ Loaded {len(sounds)} sound samples")
        return sounds

    def generate_drum_sounds(self):
        """Generate drum kit sounds"""
        return {
            'kick': self.generate_kick_sound(),
            'snare': self.generate_snare_sound(),
            'hihat_closed': self.generate_hihat_sound(0.1),
            'hihat_open': self.generate_hihat_sound(0.3),
            'tom_high': self.generate_tom_sound(400),
            'tom_mid': self.generate_tom_sound(300),
            'tom_low': self.generate_tom_sound(200),
            'crash': self.generate_cymbal_sound(0.5),
        }

    def generate_bass_sounds(self):
        """Generate bass guitar sounds"""
        return {
            'bass_c': self.generate_bass_sound(65.41),
            'bass_d': self.generate_bass_sound(73.42),
            'bass_e': self.generate_bass_sound(82.41),
            'bass_f': self.generate_bass_sound(87.31),
            'bass_g': self.generate_bass_sound(98.00),
        }

    def generate_synth_sounds(self):
        """Generate lead synth sounds"""
        return {
            'synth_c': self.generate_synth_sound(523.25),
            'synth_d': self.generate_synth_sound(587.33),
            'synth_e': self.generate_synth_sound(659.25),
            'synth_f': self.generate_synth_sound(698.46),
            'synth_g': self.generate_synth_sound(783.99),
        }

    def generate_chord_sounds(self):
        """Generate chord sounds"""
        return {
            'chord_c': self.generate_chord_sound([261.63, 329.63, 392.00]),
            'chord_g': self.generate_chord_sound([392.00, 493.88, 587.33]),
            'chord_am': self.generate_chord_sound([220.00, 261.63, 329.63]),
        }

    # Sound generation methods (same as before)
    def generate_kick_sound(self, duration=0.3):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        start_freq, end_freq = 150, 50
        freq_sweep = np.linspace(start_freq, end_freq, len(t))
        tone = np.sin(2 * np.pi * freq_sweep * t)
        envelope = np.exp(-5 * t)
        sound = (tone * envelope * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_snare_sound(self, duration=0.2):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        noise = np.random.normal(0, 0.5, len(t))
        tone = np.sin(2 * np.pi * 180 * t)
        sound = (0.7 * noise + 0.3 * tone) * np.exp(-8 * t)
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_hihat_sound(self, duration=0.1):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        sound = np.random.normal(0, 0.3, len(t)) * np.exp(-15 * t)
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_tom_sound(self, frequency, duration=0.4):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        tone = np.sin(2 * np.pi * frequency * t) * np.exp(-3 * t)
        sound = (tone * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_cymbal_sound(self, duration=0.8):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        sound = np.zeros(len(t))
        for freq in [200, 400, 800, 1600, 3200]:
            sound += 0.2 * np.sin(2 * np.pi * freq * t)
        sound += 0.3 * np.random.normal(0, 0.5, len(t))
        sound = sound * np.exp(-2 * t)
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_bass_sound(self, frequency, duration=0.5):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        fundamental = np.sin(2 * np.pi * frequency * t)
        harmonic1 = 0.3 * np.sin(2 * np.pi * 2 * frequency * t)
        harmonic2 = 0.1 * np.sin(2 * np.pi * 3 * frequency * t)
        sound = fundamental + harmonic1 + harmonic2
        attack = np.minimum(t * 20, 1)
        release = np.exp(-2 * np.maximum(t - 0.1, 0))
        sound = sound * attack * release
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_synth_sound(self, frequency, duration=0.8):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        sound = np.zeros(len(t))
        for i in range(1, 6):
            sound += (1/i) * np.sin(2 * np.pi * i * frequency * t)
        attack = np.minimum(t * 10, 1)
        release = np.exp(-1.5 * np.maximum(t - 0.2, 0))
        sound = sound * attack * release
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def generate_chord_sound(self, frequencies, duration=1.0):
        sample_rate = 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        sound = np.zeros(len(t))
        for freq in frequencies:
            sound += 0.3 * np.sin(2 * np.pi * freq * t)
        attack = np.minimum(t * 5, 1)
        release = np.exp(-2 * np.maximum(t - 0.3, 0))
        sound = sound * attack * release
        sound = (sound * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((sound, sound)))

    def play_sound(self, sound_name, volume=None):
        """Play a sound sample"""
        if sound_name in self.sounds:
            if volume is None:
                volume = self.volume
            self.sounds[sound_name].set_volume(volume)
            self.sounds[sound_name].play()
            return True
        return False

    def detect_band_gesture(self, frame):
        """Detect gesture using trained band model"""
        frame_with_hands = self.detector.find_hands(frame)
        landmarks_data = self.detector.get_all_hands_landmarks(frame)
        
        gesture_name = None
        confidence = 0.0
        left_gesture = None
        right_gesture = None
        
        if landmarks_data:
            # Extract features
            features = self.extract_band_features(landmarks_data)
            features_scaled = self.scaler.transform([features])
            
            # Predict using trained model
            prediction = self.ensemble_model.predict_proba(features_scaled)[0]
            gesture_id = np.argmax(prediction)
            confidence = np.max(prediction)
            
            gesture_name = self.gesture_names.get(gesture_id, "unknown")
            
            # Determine left/right hand
            if len(landmarks_data) == 1:
                right_gesture = gesture_name
            elif len(landmarks_data) == 2:
                hand0_x = np.mean([lm[1] for lm in landmarks_data[0]])
                hand1_x = np.mean([lm[1] for lm in landmarks_data[1]])
                
                if hand0_x < hand1_x:  # hand0 is left
                    left_gesture = gesture_name
                    right_gesture = gesture_name
                else:  # hand0 is right
                    right_gesture = gesture_name
                    left_gesture = gesture_name
        
        return frame_with_hands, left_gesture, right_gesture, confidence, landmarks_data

    def handle_band_gestures(self, left_gesture, right_gesture):
        """Handle gestures for virtual band control"""
        current_time = time.time()
        
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            return
        
        self.last_gesture_time = current_time
        
        # Single hand gestures - Instrument selection
        if left_gesture and not right_gesture:
            self.handle_left_hand_gesture(left_gesture)
        elif right_gesture and not left_gesture:
            self.handle_right_hand_gesture(right_gesture)
        # Dual hand gestures - Band patterns
        elif left_gesture and right_gesture:
            self.handle_dual_hand_gestures(left_gesture, right_gesture)

    def handle_left_hand_gesture(self, gesture):
        """Left hand controls instrument selection and mode"""
        if gesture == 'fist':
            self.current_mode = "drum_kit"
            print("🥁 Mode: Drum Kit")
            self.play_sound('kick', 0.3)
        elif gesture == 'open_palm':
            self.current_mode = "bass_guitar"
            print("🎸 Mode: Bass Guitar")
            self.play_sound('bass_c', 0.4)
        elif gesture == 'peace':
            self.current_mode = "lead_synth"
            print("🎹 Mode: Lead Synth")
            self.play_sound('synth_c', 0.5)
        elif gesture == 'thumbs_up':
            self.current_mode = "full_band"
            print("🎵 Mode: Full Band")
            self.play_sound('chord_c', 0.6)

    def handle_right_hand_gesture(self, gesture):
        """Right hand plays notes/rhythms in current mode"""
        if self.current_mode == "drum_kit":
            self.play_drum_kit(gesture)
        elif self.current_mode == "bass_guitar":
            self.play_bass_guitar(gesture)
        elif self.current_mode == "lead_synth":
            self.play_lead_synth(gesture)
        elif self.current_mode == "full_band":
            self.play_full_band(gesture)

    def handle_dual_hand_gestures(self, left_gesture, right_gesture):
        """Dual hand gestures create complex patterns"""
        gesture_combo = f"{left_gesture}+{right_gesture}"
        print(f"🎶 Dual-hand: {gesture_combo}")
        
        # Drum patterns
        if left_gesture == 'fist' and right_gesture == 'fist':
            self.play_drum_pattern(['kick', 'snare', 'kick', 'snare'])
        elif left_gesture == 'fist' and right_gesture == 'open_palm':
            self.play_drum_pattern(['kick', 'hihat_closed', 'snare', 'hihat_closed'])
        elif left_gesture == 'peace' and right_gesture == 'peace':
            self.play_chord_progression(['chord_c', 'chord_g', 'chord_am'])

    def play_drum_kit(self, gesture):
        """Play drum kit sounds"""
        drum_map = {
            'fist': 'kick',
            'open_palm': 'snare',
            'peace': 'hihat_closed',
            'thumbs_up': 'crash',
            'thumbs_down': 'tom_high'
        }
        
        if gesture in drum_map:
            self.play_sound(drum_map[gesture])

    def play_bass_guitar(self, gesture):
        """Play bass guitar notes"""
        bass_map = {
            'fist': 'bass_c',
            'open_palm': 'bass_d',
            'peace': 'bass_e',
            'thumbs_up': 'bass_f',
            'thumbs_down': 'bass_g'
        }
        
        if gesture in bass_map:
            self.play_sound(bass_map[gesture])

    def play_lead_synth(self, gesture):
        """Play lead synth notes"""
        synth_map = {
            'fist': 'synth_c',
            'open_palm': 'synth_d',
            'peace': 'synth_e',
            'thumbs_up': 'synth_f',
            'thumbs_down': 'synth_g'
        }
        
        if gesture in synth_map:
            self.play_sound(synth_map[gesture])

    def play_full_band(self, gesture):
        """Play full band patterns"""
        band_map = {
            'fist': ('kick', 'bass_c'),
            'open_palm': ('snare', 'bass_d'),
            'peace': ('hihat_open', 'synth_c'),
            'thumbs_up': ('crash', 'chord_c')
        }
        
        if gesture in band_map:
            drum, instrument = band_map[gesture]
            self.play_sound(drum, 0.4)
            self.play_sound(instrument, 0.6)

    def play_drum_pattern(self, pattern):
        """Play a drum pattern with timing"""
        def play_pattern():
            beat_interval = 60.0 / self.tempo
            for sound in pattern:
                self.play_sound(sound)
                time.sleep(beat_interval)
        
        threading.Thread(target=play_pattern, daemon=True).start()

    def play_chord_progression(self, chords):
        """Play a chord progression"""
        def play_progression():
            chord_interval = 240.0 / self.tempo
            for chord in chords:
                self.play_sound(chord)
                time.sleep(chord_interval)
        
        threading.Thread(target=play_progression, daemon=True).start()

    def draw_band_interface(self, frame, left_gesture, right_gesture, landmarks_data, confidence):
        """Draw virtual band interface"""
        h, w = frame.shape[:2]
        
        # Title and mode
        cv2.putText(frame, "🎵 TRAINED VIRTUAL BAND", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        mode_colors = {
            "drum_kit": (255, 200, 0),
            "bass_guitar": (0, 255, 0),
            "lead_synth": (255, 0, 255),
            "full_band": (0, 255, 255)
        }
        
        mode_color = mode_colors.get(self.current_mode, (255, 255, 255))
        cv2.putText(frame, f"Mode: {self.current_mode.upper()}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        
        cv2.putText(frame, f"Tempo: {self.tempo} BPM", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.putText(frame, f"Confidence: {confidence:.3f}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if confidence > 0.8 else (0, 0, 255), 2)
        
        # Hand gestures
        if left_gesture:
            cv2.putText(frame, f"Left: {left_gesture}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2)
        
        if right_gesture:
            cv2.putText(frame, f"Right: {right_gesture}", (10, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        
        # Instructions panel
        instructions_bg = np.zeros((250, 350, 3), dtype=np.uint8)
        instructions_bg[:,:] = (40, 40, 60)
        
        instructions = [
            "LEFT HAND (Mode Select):",
            "👊 Fist = Drum Kit",
            "✋ Palm = Bass Guitar", 
            "✌️ Peace = Lead Synth",
            "👍 Thumb Up = Full Band",
            "",
            "RIGHT HAND (Play):",
            "👊 = Kick / C Note",
            "✋ = Snare / D Note",
            "✌️ = HiHat / E Note",
            "👍 = Crash / F Note",
            "👎 = Tom / G Note",
            "",
            "Press 'q' to quit"
        ]
        
        for i, instruction in enumerate(instructions):
            color = (0, 255, 255) if i in [0, 6] else (200, 200, 255)
            cv2.putText(instructions_bg, instruction, (10, 20 + i * 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        frame[10:260, w-360:w-10] = instructions_bg
        
        return frame

    def start_band_mode(self):
        """Start the virtual band composer"""
        self.running = True
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not access camera")
            return
        
        print("\n🎵 TRAINED VIRTUAL BAND STARTED!")
        print("🤖 Using your trained band gesture model")
        print("🎸 Show gestures to control the virtual band!")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            # Detect gestures using trained model
            frame_with_hands, left_gesture, right_gesture, confidence, landmarks_data = self.detect_band_gesture(frame)
            
            # Handle band control
            self.handle_band_gestures(left_gesture, right_gesture)
            
            # Draw interface
            frame_with_ui = self.draw_band_interface(frame_with_hands, left_gesture, right_gesture, landmarks_data, confidence)
            
            cv2.imshow('Trained Virtual Band', frame_with_ui)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        self.running = False
        cap.release()
        cv2.destroyAllWindows()
        self.cleanup()
        print("\n🎵 Virtual Band Stopped")

    def cleanup(self):
        """Clean up resources"""
        pygame.mixer.quit()
        pygame.quit()
        print("✅ Resources cleaned up")

def main():
    """Main function for band composer"""
    print("🚀 Starting Trained Virtual Band Composer...")
    
    try:
        band = VirtualBandComposer()
        band.start_band_mode()
    except KeyboardInterrupt:
        print("\n🛑 Band interrupted by user")
    except Exception as e:
        print(f"❌ Error in virtual band: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("🎵 Thank you for jamming with the Virtual Band!")

if __name__ == "__main__":
    main()