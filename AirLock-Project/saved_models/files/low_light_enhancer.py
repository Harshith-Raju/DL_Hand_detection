import cv2
import numpy as np
import argparse

class LowLightEnhancer:
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        
    def enhance_brightness(self, image, gamma=1.5):
        """Apply gamma correction for brightness"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def enhance_contrast(self, image):
        """Apply CLAHE for contrast enhancement"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:,:,0] = self.clahe.apply(lab[:,:,0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            enhanced = self.clahe.apply(image)
        return enhanced
    
    def denoise_image(self, image):
        """Remove noise from low-light images"""
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    
    def full_enhancement(self, image):
        """Complete low-light enhancement pipeline"""
        # Step 1: Brightness enhancement
        bright = self.enhance_brightness(image, gamma=1.8)
        
        # Step 2: Contrast enhancement
        contrast = self.enhance_contrast(bright)
        
        # Step 3: Denoising
        final = self.denoise_image(contrast)
        
        return final
    
    def adaptive_enhancement(self, image, dark_threshold=50):
        """Adaptive enhancement based on image brightness"""
        # Calculate image brightness
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        if avg_brightness < dark_threshold:
            print(f"Low light detected: {avg_brightness:.1f} - Applying enhancement")
            return self.full_enhancement(image)
        else:
            print(f"Normal light: {avg_brightness:.1f} - Using original image")
            return image

def test_low_light_enhancement():
    """Test the low-light enhancement"""
    enhancer = LowLightEnhancer()
    cap = cv2.VideoCapture(0)
    
    print("Low Light Enhancement Test")
    print("Press 'e' to toggle enhancement")
    print("Press 'q' to quit")
    
    enhance_mode = True
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if enhance_mode:
            enhanced = enhancer.adaptive_enhancement(frame)
            status = "ENHANCED MODE"
            color = (0, 255, 0)
        else:
            enhanced = frame
            status = "NORMAL MODE" 
            color = (0, 0, 255)
        
        # Display status
        cv2.putText(enhanced, status, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Calculate and display brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        cv2.putText(enhanced, f"Brightness: {brightness:.1f}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Low Light Enhancement', enhanced)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('e'):
            enhance_mode = not enhance_mode
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_low_light_enhancement()