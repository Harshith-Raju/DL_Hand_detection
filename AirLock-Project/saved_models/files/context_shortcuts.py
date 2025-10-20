import pyautogui
import psutil
import time
import threading
from gesture_recognizer import GestureRecognizer
import cv2
import os

class ContextShortcutManager:
    def __init__(self):
        self.recognizer = GestureRecognizer()
        self.running = False
        self.current_app = None
        
        # Define gesture to action mappings for different apps
        self.shortcut_mappings = {
            'default': {
                'fist': self.take_screenshot,
                'open_palm': self.show_desktop,
                'peace': self.next_tab,
                'thumbs_up': self.volume_up,
                'thumbs_down': self.volume_down,
                'ok_sign': self.open_terminal,
                'fist_fist': self.lock_screen,
                'palm_palm': self.open_file_manager
            },
            'chrome': {
                'fist': self.close_tab,
                'open_palm': self.new_tab,
                'peace': self.next_tab,
                'ok_sign': self.bookmark_page,
                'thumbs_up': self.scroll_up,
                'thumbs_down': self.scroll_down
            },
            'firefox': {
                'fist': self.close_tab,
                'open_palm': self.new_tab, 
                'peace': self.next_tab,
                'ok_sign': self.bookmark_page
            },
            'code': {
                'fist': self.comment_code,
                'open_palm': self.format_code,
                'peace': self.toggle_terminal,
                'thumbs_up': self.increase_font,
                'thumbs_down': self.decrease_font
            },
            'pycharm': {
                'fist': self.comment_code,
                'open_palm': self.run_code,
                'peace': self.debug_code,
                'thumbs_up': self.increase_font
            },
            'powerpoint': {
                'peace': self.next_slide,
                'fist': self.previous_slide,
                'open_palm': self.start_presentation,
                'thumbs_up': self.slide_first,
                'thumbs_down': self.slide_last
            },
            'vlc': {
                'open_palm': self.play_pause,
                'peace': self.next_track,
                'fist': self.previous_track,
                'thumbs_up': self.volume_up,
                'thumbs_down': self.volume_down
            },
            'spotify': {
                'open_palm': self.play_pause,
                'peace': self.next_track,
                'fist': self.previous_track,
                'thumbs_up': self.volume_up,
                'thumbs_down': self.volume_down,
                'ok_sign': self.like_song
            }
        }
        
        # Cooldown to prevent multiple triggers
        self.last_trigger_time = 0
        self.cooldown = 1.0  # seconds
    
    def get_active_application(self):
        """Get currently active application name"""
        try:
            active_window = pyautogui.getActiveWindow()
            if active_window:
                app_name = active_window.title.lower()
                
                # Map window title to application
                if 'chrome' in app_name or 'google chrome' in app_name:
                    return 'chrome'
                elif 'firefox' in app_name:
                    return 'firefox'
                elif 'visual studio code' in app_name or 'code' in app_name:
                    return 'code'
                elif 'pycharm' in app_name:
                    return 'pycharm'
                elif 'powerpoint' in app_name or 'ppt' in app_name:
                    return 'powerpoint'
                elif 'vlc' in app_name:
                    return 'vlc'
                elif 'spotify' in app_name:
                    return 'spotify'
                else:
                    return 'default'
        except:
            pass
        
        return 'default'
    
    def execute_shortcut(self, gesture_name):
        """Execute shortcut based on current app and gesture"""
        current_time = time.time()
        if current_time - self.last_trigger_time < self.cooldown:
            return
        
        app = self.get_active_application()
        print(f"App: {app}, Gesture: {gesture_name}")
        
        # Get appropriate mapping
        mapping = self.shortcut_mappings.get(app, self.shortcut_mappings['default'])
        action = mapping.get(gesture_name)
        
        if action:
            try:
                action()
                self.last_trigger_time = current_time
                print(f"✓ Executed: {gesture_name} → {action.__name__}")
            except Exception as e:
                print(f"✗ Error executing {gesture_name}: {e}")
        else:
            print(f"✗ No action defined for {gesture_name} in {app}")
    
    # System Actions
    def take_screenshot(self):
        pyautogui.screenshot('gesture_screenshot.png')
        print("Screenshot saved!")
    
    def show_desktop(self):
        pyautogui.hotkey('win', 'd')
    
    def next_tab(self):
        pyautogui.hotkey('ctrl', 'tab')
    
    def volume_up(self):
        pyautogui.press('volumeup')
    
    def volume_down(self):
        pyautogui.press('volumedown')
    
    def open_terminal(self):
        pyautogui.hotkey('win', 'r')
        pyautogui.write('cmd' if os.name == 'nt' else 'terminal')
        pyautogui.press('enter')
    
    def lock_screen(self):
        pyautogui.hotkey('win', 'l')
    
    def open_file_manager(self):
        pyautogui.hotkey('win', 'e')
    
    # Browser Actions
    def close_tab(self):
        pyautogui.hotkey('ctrl', 'w')
    
    def new_tab(self):
        pyautogui.hotkey('ctrl', 't')
    
    def bookmark_page(self):
        pyautogui.hotkey('ctrl', 'd')
    
    def scroll_up(self):
        pyautogui.scroll(100)
    
    def scroll_down(self):
        pyautogui.scroll(-100)
    
    # Code Editor Actions
    def comment_code(self):
        pyautogui.hotkey('ctrl', '/')
    
    def format_code(self):
        pyautogui.hotkey('alt', 'shift', 'f')
    
    def toggle_terminal(self):
        pyautogui.hotkey('ctrl', '`')
    
    def run_code(self):
        pyautogui.hotkey('shift', 'f10')
    
    def debug_code(self):
        pyautogui.hotkey('shift', 'f9')
    
    def increase_font(self):
        pyautogui.hotkey('ctrl', '+')
    
    def decrease_font(self):
        pyautogui.hotkey('ctrl', '-')
    
    # PowerPoint Actions
    def next_slide(self):
        pyautogui.press('pagedown')
    
    def previous_slide(self):
        pyautogui.press('pageup')
    
    def start_presentation(self):
        pyautogui.press('f5')
    
    def slide_first(self):
        pyautogui.press('home')
    
    def slide_last(self):
        pyautogui.press('end')
    
    # Media Actions
    def play_pause(self):
        pyautogui.press('playpause')
    
    def next_track(self):
        pyautogui.press('nexttrack')
    
    def previous_track(self):
        pyautogui.press('prevtrack')
    
    def like_song(self):
        pyautogui.press('f5')  # Spotify like shortcut
    
    def start_shortcut_mode(self):
        """Start the context-aware shortcut system"""
        self.running = True
        cap = cv2.VideoCapture(0)
        
        print("Context-Aware Shortcut System Started!")
        print("Available gestures will change based on active application")
        print("Press 'q' to quit")
        
        last_app = None
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            # Recognize gesture
            frame_with_hands, gesture_id, confidence, landmarks_data = self.recognizer.recognize_gesture(frame)
            
            # Get current app
            current_app = self.get_active_application()
            if current_app != last_app:
                print(f"Switched to: {current_app}")
                last_app = current_app
            
            # Display current app and available gestures
            cv2.putText(frame_with_hands, f"App: {current_app}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show available gestures for current app
            mapping = self.shortcut_mappings.get(current_app, self.shortcut_mappings['default'])
            gesture_text = "Gestures: " + ", ".join(mapping.keys())
            cv2.putText(frame_with_hands, gesture_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Execute shortcut if confident gesture detected
            if gesture_id is not None and confidence > 0.9:
                gesture_name = self.recognizer.get_gesture_name(gesture_id)
                cv2.putText(frame_with_hands, f"Detected: {gesture_name}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                self.execute_shortcut(gesture_name)
            
            cv2.imshow('Context Shortcuts', frame_with_hands)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.running = False
        cap.release()
        cv2.destroyAllWindows()
        print("Context Shortcut System Stopped")

def main():
    manager = ContextShortcutManager()
    manager.start_shortcut_mode()

if __name__ == "__main__":
    main()