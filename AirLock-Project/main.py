import cv2
import sys
import os
import threading
import time
from datetime import datetime

# Add modules to path
sys.path.append('modules')

from hand_detector import HandDetector
from gesture_recognizer import GestureRecognizer
from low_light_enhancer import LowLightEnhancer
from gesture_authenticator import GestureAuthenticator
from context_shortcuts import ContextShortcutManager
from music_composer import GestureMusicComposer

class AirLockSystem:
    def __init__(self):
        self.current_mode = "authentication"  # Default mode
        self.system_locked = True
        self.authenticated_user = None
        
        # Initialize components
        self.detector = HandDetector(max_hands=2)
        self.recognizer = GestureRecognizer()
        self.enhancer = LowLightEnhancer()
        self.authenticator = GestureAuthenticator()
        self.shortcut_manager = ContextShortcutManager()
        self.music_composer = GestureMusicComposer()
        
        # System state
        self.running = False
        self.performance_stats = {
            'fps': 0,
            'frame_count': 0,
            'start_time': time.time()
        }
        
        print("🚀 AirLock+ System Initialized!")
    
    def update_performance_stats(self):
        """Update FPS and performance statistics"""
        self.performance_stats['frame_count'] += 1
        if self.performance_stats['frame_count'] % 30 == 0:
            elapsed = time.time() - self.performance_stats['start_time']
            self.performance_stats['fps'] = 30 / elapsed
            self.performance_stats['start_time'] = time.time()
    
    def draw_interface(self, img, mode, status):
        """Draw the main interface overlay"""
        h, w, _ = img.shape
        
        # Draw header
        cv2.putText(img, "AirLock+ Gesture Control System", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Draw mode and status
        cv2.putText(img, f"Mode: {mode.upper()}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        status_color = (0, 255, 0) if status == "UNLOCKED" else (0, 0, 255)
        cv2.putText(img, f"Status: {status}", (10, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Draw performance info
        cv2.putText(img, f"FPS: {self.performance_stats['fps']:.1f}", (w - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw user info if authenticated
        if self.authenticated_user:
            cv2.putText(img, f"User: {self.authenticated_user}", (10, 130), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw mode instructions
        instructions = self.get_mode_instructions(mode)
        for i, instruction in enumerate(instructions):
            cv2.putText(img, instruction, (10, 160 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Draw current time
        current_time = datetime.now().strftime("%H:%M:%S")
        cv2.putText(img, current_time, (w - 120, h - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return img
    
    def get_mode_instructions(self, mode):
        """Get instructions for current mode"""
        instructions = {
            "authentication": [
                "AUTHENTICATION MODE:",
                "• Press 'r' to Register new user",
                "• Press 'l' to Login with gestures", 
                "• Press 'm' to switch to Music mode",
                "• Press 's' to switch to Shortcuts mode",
                "• Press 'q' to Quit"
            ],
            "shortcuts": [
                "CONTEXT SHORTCUTS MODE:",
                "• Gestures trigger different actions per app",
                "• ✊: Screenshot (Desktop) / Close Tab (Browser)",
                "• ✋: Show Desktop / New Tab", 
                "• ✌️: Next Tab / Next Slide (PowerPoint)",
                "• 👍: Volume Up / Scroll Up",
                "• 👎: Volume Down / Scroll Down",
                "• Press 'a' to return to Authentication",
                "• Press 'm' to switch to Music mode"
            ],
            "music": [
                "MUSIC COMPOSER MODE:",
                "• ✊, ✋, ✌️: Play different chords",
                "• 👍: Increase tempo",
                "• 👎: Decrease tempo", 
                "• 👌: Next instrument",
                "• 🤘: Previous instrument",
                "• 🤙: Increase volume",
                "• 🖖: Decrease volume",
                "• Press 'a' to return to Authentication",
                "• Press 's' to switch to Shortcuts mode"
            ]
        }
        return instructions.get(mode, ["Mode instructions not available"])
    
    def handle_authentication_mode(self, img, key):
        """Handle authentication mode logic"""
        display_img = img.copy()
        
        if not self.system_locked:
            cv2.putText(display_img, "SYSTEM UNLOCKED - Press 'a' to lock", (w//2 - 150, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            return display_img
        
        # Show authentication prompt
        cv2.putText(display_img, "SYSTEM LOCKED - Authenticate to continue", (w//2 - 200, h//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(display_img, "Press 'r' to Register, 'l' to Login", (w//2 - 180, h//2 + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Handle registration/login via key presses
        if key == ord('r'):
            self.register_new_user()
        elif key == ord('l'):
            self.login_user()
            
        return display_img
    
    def register_new_user(self):
        """Handle new user registration"""
        print("\n=== USER REGISTRATION ===")
        username = input("Enter username: ")
        
        print("\nAvailable gestures:")
        print("Single: fist, open_palm, peace, thumbs_up, thumbs_down, ok_sign, rock, call_me, live_long")
        print("Dual: fist_fist, palm_palm, peace_peace, fist_palm, palm_fist, fist_peace, peace_fist")
        
        sequence = input("Enter gesture sequence (comma-separated, e.g., 'fist,peace,open_palm'): ")
        sequence = [gesture.strip() for gesture in sequence.split(',')]
        
        if self.authenticator.register_user(username, sequence):
            print(f"✅ User '{username}' registered successfully!")
        else:
            print("❌ Registration failed!")
    
    def login_user(self):
        """Handle user login"""
        print("\n=== USER LOGIN ===")
        username = input("Enter username: ")
        
        if self.authenticator.authenticate_user(username):
            self.system_locked = False
            self.authenticated_user = username
            print(f"✅ Welcome {username}! System unlocked.")
        else:
            print("❌ Authentication failed!")
    
    def run_shortcuts_mode(self):
        """Run context shortcuts in a separate thread"""
        print("🚀 Starting Context Shortcuts Mode...")
        self.shortcut_manager.start_shortcut_mode()
    
    def run_music_mode(self):
        """Run music composer in a separate thread"""
        print("🎵 Starting Music Composer Mode...")
        self.music_composer.start_music_mode()
    
    def main_loop(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not access camera")
            return
        
        print("\n🎯 AirLock+ System Started!")
        print("📋 Available Modes:")
        print("   • Authentication (Default) - Secure login with gestures")
        print("   • Shortcuts - Context-aware system controls") 
        print("   • Music - Gesture-based music composition")
        
        # Create named window
        cv2.namedWindow('AirLock+ System', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AirLock+ System', 1000, 700)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame from camera")
                break
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Apply low-light enhancement if needed
            enhanced_frame = self.enhancer.adaptive_enhancement(frame)
            
            # Update performance stats
            self.update_performance_stats()
            
            # Process based on current mode
            if self.current_mode == "authentication":
                display_frame = enhanced_frame
                display_frame = self.detector.find_hands(display_frame)
                
                # Get key input
                key = cv2.waitKey(1) & 0xFF
                
                # Handle authentication interface
                h, w = display_frame.shape[:2]
                if self.system_locked:
                    cv2.putText(display_frame, "🔒 SYSTEM LOCKED", (w//2 - 100, h//2 - 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(display_frame, "Press 'r' to Register, 'l' to Login", (w//2 - 180, h//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                else:
                    cv2.putText(display_frame, "🔓 SYSTEM UNLOCKED", (w//2 - 120, h//2 - 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(display_frame, f"Welcome {self.authenticated_user}!", (w//2 - 100, h//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(display_frame, "Press 's' for Shortcuts, 'm' for Music", (w//2 - 200, h//2 + 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                # Handle key presses for authentication mode
                if key == ord('r') and self.system_locked:
                    self.register_new_user()
                elif key == ord('l') and self.system_locked:
                    self.login_user()
                elif key == ord('a'):
                    self.system_locked = True
                    self.authenticated_user = None
                    print("🔒 System locked")
                elif key == ord('s') and not self.system_locked:
                    self.current_mode = "shortcuts"
                    # Start shortcuts in separate thread
                    threading.Thread(target=self.run_shortcuts_mode, daemon=True).start()
                elif key == ord('m') and not self.system_locked:
                    self.current_mode = "music" 
                    # Start music in separate thread
                    threading.Thread(target=self.run_music_mode, daemon=True).start()
                
            elif self.current_mode == "shortcuts":
                # In shortcuts mode, the shortcut manager handles the display
                # We'll just show a status screen
                display_frame = enhanced_frame
                cv2.putText(display_frame, "SHORTCUTS MODE ACTIVE", (w//2 - 150, h//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(display_frame, "Check console for gesture actions", (w//2 - 180, h//2 + 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 'a' to return to Authentication", (w//2 - 200, h//2 + 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('a'):
                    self.current_mode = "authentication"
                    print("🔐 Returning to Authentication mode")
                    
            elif self.current_mode == "music":
                # In music mode, the music composer handles the display
                display_frame = enhanced_frame
                cv2.putText(display_frame, "MUSIC MODE ACTIVE", (w//2 - 120, h//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(display_frame, "Check console for music controls", (w//2 - 180, h//2 + 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 'a' to return to Authentication", (w//2 - 200, h//2 + 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('a'):
                    self.current_mode = "authentication"
                    print("🔐 Returning to Authentication mode")
            
            # Draw main interface
            status = "UNLOCKED" if not self.system_locked else "LOCKED"
            display_frame = self.draw_interface(display_frame, self.current_mode, status)
            
            # Display the frame
            cv2.imshow('AirLock+ System', display_frame)
            
            # Global quit command
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Shutting down AirLock+ System...")
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Stop any running modes
        if hasattr(self.shortcut_manager, 'running'):
            self.shortcut_manager.running = False
        if hasattr(self.music_composer, 'running'):
            self.music_composer.running = False
        
        print("✅ AirLock+ System shut down successfully!")

def print_banner():
    """Print system banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║         █████╗ ██╗██████╗ ██╗      ██████╗  ██████╗██╗  ██╗ ║
    ║        ██╔══██╗██║██╔══██╗██║     ██╔═══██╗██╔════╝╚██╗██╔╝ ║
    ║        ███████║██║██████╔╝██║     ██║   ██║██║      ╚███╔╝  ║
    ║        ██╔══██║██║██╔══██╗██║     ██║   ██║██║      ██╔██╗  ║
    ║        ██║  ██║██║██║  ██║███████╗╚██████╔╝╚██████╗██╔╝ ██╗ ║
    ║        ╚═╝  ╚═╝╚═╝╚═╝  ╚═╝╚══════╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝ ║
    ║                                                              ║
    ║              Secure Gesture Authentication & Control         ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def main():
    """Main entry point"""
    print_banner()
    
    # Check if required modules exist
    required_modules = [
        'modules/hand_detector.py',
        'modules/gesture_recognizer.py', 
        'modules/low_light_enhancer.py',
        'modules/gesture_authenticator.py',
        'modules/context_shortcuts.py',
        'modules/music_composer.py'
    ]
    
    for module in required_modules:
        if not os.path.exists(module):
            print(f"❌ Error: Missing required module {module}")
            print("Please make sure all module files are in the 'modules' directory")
            return
    
    # Check if models are trained
    if not os.path.exists('saved_models'):
        print("⚠️  Warning: No trained models found.")
        print("Please train the gesture recognition model first:")
        print("1. Run: python modules/data_collection.py")
        print("2. Run: python modules/data_preprocessing.py") 
        print("3. Run: python modules/gesture_model.py")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    try:
        # Initialize and run the system
        airlock_system = AirLockSystem()
        airlock_system.main_loop()
        
    except KeyboardInterrupt:
        print("\n👋 Shutdown requested by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please check your camera connection and dependencies")

if __name__ == "__main__":
    main()