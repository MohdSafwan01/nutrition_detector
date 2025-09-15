"""
Facial Analysis Module for Malnutrition Detection

This module analyzes facial features to detect indicators of malnutrition in children.
Uses computer vision techniques to identify visual signs such as:
- Facial thinness and wasting
- Sunken cheeks and eyes
- Overall facial structure changes

Author: Child Nutrition Risk Detector Team
"""

import cv2
import numpy as np
import os
import traceback

# Try to import joblib for model loading
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    print("Warning: joblib not available. Face analysis models cannot be loaded.")
    JOBLIB_AVAILABLE = False

# Try to import PIL for additional image processing
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    print("Warning: PIL not available. Some image processing features may be limited.")
    PIL_AVAILABLE = False


class FaceAnalyzer:
    """
    Analyzes facial features for malnutrition indicators
    """
    
    def __init__(self):
        """Initialize face analyzer with cascade classifier and models"""
        self.face_cascade = None
        self.model = None
        self.model_path = "models/face_model.pkl"
        
        # Initialize OpenCV cascade classifier
        self._initialize_face_detection()
        
        # Try to load pre-trained face analysis model
        self._load_face_model()
        
        print("FaceAnalyzer initialized successfully")
    
    def _initialize_face_detection(self):
        """Initialize face detection using OpenCV"""
        try:
            # Try to load the default face cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                if self.face_cascade.empty():
                    print("Warning: Face cascade classifier failed to load properly")
                    self.face_cascade = None
                else:
                    print("Face detection cascade loaded successfully")
            else:
                print(f"Warning: Face cascade file not found at {cascade_path}")
                self.face_cascade = None
        except Exception as e:
            print(f"Error initializing face detection: {e}")
            self.face_cascade = None
    
    def _load_face_model(self):
        """Load pre-trained face analysis model if available"""
        if not JOBLIB_AVAILABLE:
            print("Cannot load face model: joblib not available")
            return
        
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                print("Face analysis model loaded successfully")
            except Exception as e:
                print(f"Could not load face model from {self.model_path}: {e}")
                self.model = None
        else:
            print(f"Face model not found at {self.model_path}. Using rule-based analysis.")
    
    def analyze_face(self, image_path):
        """
        Analyze facial features for malnutrition indicators
        
        Args:
            image_path (str): Path to the face image
            
        Returns:
            float: Risk score between 0 (healthy) and 1 (malnourished)
        """
        try:
            # Validate image path
            if not os.path.exists(image_path):
                print(f"Error: Image file not found: {image_path}")
                return 0.5
            
            # Load and validate image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not load image: {image_path}")
                return 0.5
            
            print(f"Analyzing face image: {image_path}")
            print(f"Image dimensions: {image.shape}")
            
            # Convert to grayscale for processing
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect face region
            face_roi = self._detect_face_region(gray)
            if face_roi is None:
                print("Warning: No face detected, analyzing full image")
                face_roi = gray
            
            # Extract facial features
            features = self._extract_facial_features(face_roi)
            if not features:
                print("Warning: Could not extract features, using default risk")
                return 0.5
            
            # Calculate risk score
            if self.model and len(features) >= 10:  # Ensure we have enough features
                risk_score = self._ml_risk_assessment(features)
                print(f"ML model risk assessment: {risk_score:.3f}")
            else:
                risk_score = self._rule_based_assessment(features, face_roi)
                print(f"Rule-based risk assessment: {risk_score:.3f}")
            
            # Ensure score is in valid range
            final_score = min(max(risk_score, 0), 1)
            print(f"Final face analysis score: {final_score:.3f}")
            
            return final_score
            
        except Exception as e:
            print(f"Error in face analysis: {str(e)}")
            print(traceback.format_exc())
            return 0.5
    
    def _detect_face_region(self, gray_image):
        """
        Detect face region in the image
        
        Args:
            gray_image (numpy.ndarray): Grayscale image
            
        Returns:
            numpy.ndarray: Face region or None if no face detected
        """
        if self.face_cascade is None:
            return None
        
        try:
            # Detect faces using cascade classifier
            faces = self.face_cascade.detectMultiScale(
                gray_image, 
                scaleFactor=1.1, 
                minNeighbors=5,
                minSize=(30, 30),
                maxSize=(500, 500)
            )
            
            if len(faces) == 0:
                print("No faces detected with cascade classifier")
                return None
            
            # Use the largest detected face
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            
            # Add some padding around the face
            padding = int(min(w, h) * 0.1)
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(gray_image.shape[1] - x, w + 2 * padding)
            h = min(gray_image.shape[0] - y, h + 2 * padding)
            
            face_roi = gray_image[y:y+h, x:x+w]
            print(f"Face detected: position=({x},{y}), size=({w},{h})")
            
            return face_roi
            
        except Exception as e:
            print(f"Error in face detection: {e}")
            return None
    
    def _extract_facial_features(self, face_roi):
        """
        Extract relevant features from facial region of interest
        
        Args:
            face_roi (numpy.ndarray): Face region image
            
        Returns:
            list: List of extracted features
        """
        if face_roi is None or face_roi.size == 0:
            return []
        
        features = []
        
        try:
            height, width = face_roi.shape
            
            # Basic geometric features
            aspect_ratio = height / width if width > 0 else 1.0
            features.append(aspect_ratio)
            
            # Intensity statistics (overall brightness and contrast)
            mean_intensity = np.mean(face_roi)
            std_intensity = np.std(face_roi)
            median_intensity = np.median(face_roi)
            
            features.extend([mean_intensity, std_intensity, median_intensity])
            
            # Edge density (indicates facial structure definition)
            try:
                edges = cv2.Canny(face_roi, 50, 150)
                edge_density = np.sum(edges > 0) / (height * width) if (height * width) > 0 else 0
                features.append(edge_density)
            except:
                features.append(0.0)
            
            # Regional analysis
            # Eye region (upper 30% of face)
            eye_region = face_roi[0:int(height*0.3), :]
            if eye_region.size > 0:
                eye_mean = np.mean(eye_region)
                eye_std = np.std(eye_region)
                features.extend([eye_mean, eye_std])
            else:
                features.extend([0.0, 0.0])
            
            # Cheek region (middle 40% of face, excluding center 30%)
            cheek_start_y = int(height * 0.3)
            cheek_end_y = int(height * 0.7)
            left_cheek = face_roi[cheek_start_y:cheek_end_y, 0:int(width*0.35)]
            right_cheek = face_roi[cheek_start_y:cheek_end_y, int(width*0.65):width]
            
            if left_cheek.size > 0 and right_cheek.size > 0:
                cheek_mean = (np.mean(left_cheek) + np.mean(right_cheek)) / 2
                cheek_std = (np.std(left_cheek) + np.std(right_cheek)) / 2
                features.extend([cheek_mean, cheek_std])
            else:
                features.extend([0.0, 0.0])
            
            # Jaw region (bottom 30% of face)
            jaw_region = face_roi[int(height*0.7):height, :]
            if jaw_region.size > 0:
                jaw_mean = np.mean(jaw_region)
                jaw_std = np.std(jaw_region)
                features.extend([jaw_mean, jaw_std])
            else:
                features.extend([0.0, 0.0])
            
            # Texture analysis using Local Binary Pattern approximation
            try:
                # Simple texture measure using gradient magnitude
                grad_x = cv2.Sobel(face_roi, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(face_roi, cv2.CV_64F, 0, 1, ksize=3)
                gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
                texture_measure = np.mean(gradient_magnitude)
                features.append(texture_measure)
            except:
                features.append(0.0)
            
            # Symmetry measure (compare left and right halves)
            try:
                mid_x = width // 2
                left_half = face_roi[:, :mid_x]
                right_half = cv2.flip(face_roi[:, mid_x:], 1)  # Flip right half
                
                # Resize to ensure same dimensions
                min_width = min(left_half.shape[1], right_half.shape[1])
                left_half = left_half[:, :min_width]
                right_half = right_half[:, :min_width]
                
                if left_half.shape == right_half.shape:
                    symmetry = cv2.matchTemplate(left_half.astype(np.float32), 
                                               right_half.astype(np.float32), 
                                               cv2.TM_CCOEFF_NORMED)[0][0]
                    features.append(abs(symmetry))
                else:
                    features.append(0.5)
            except:
                features.append(0.5)
            
            print(f"Extracted {len(features)} facial features")
            return features
            
        except Exception as e:
            print(f"Error extracting facial features: {e}")
            return []
    
    def _ml_risk_assessment(self, features):
        """
        Use machine learning model for risk assessment
        
        Args:
            features (list): Extracted facial features
            
        Returns:
            float: Risk score from ML model
        """
        try:
            feature_array = np.array(features).reshape(1, -1)
            
            if hasattr(self.model, 'predict_proba'):
                # Classification model with probability output
                probabilities = self.model.predict_proba(feature_array)[0]
                if len(probabilities) >= 2:
                    risk_score = probabilities[1]  # Probability of malnutrition class
                else:
                    risk_score = probabilities[0]
            elif hasattr(self.model, 'predict'):
                # Regression model or simple prediction
                prediction = self.model.predict(feature_array)[0]
                risk_score = float(prediction)
            else:
                print("Warning: Model does not have predict method")
                return 0.5
            
            return risk_score
            
        except Exception as e:
            print(f"Error in ML risk assessment: {e}")
            return 0.5
    
    def _rule_based_assessment(self, features, face_roi):
        """
        Rule-based malnutrition risk assessment
        
        Args:
            features (list): Extracted facial features
            face_roi (numpy.ndarray): Face region image
            
        Returns:
            float: Risk score based on rules
        """
        if not features or len(features) < 5:
            return 0.5
        
        risk_factors = []
        
        try:
            # Facial thinness (high aspect ratio)
            if len(features) > 0 and features[0] > 1.3:
                risk_factors.append(0.25)
                print("Risk factor: Facial thinness detected")
            
            # Low overall brightness (may indicate poor health)
            if len(features) > 1 and features[1] < 100:
                risk_factors.append(0.15)
                print("Risk factor: Low facial brightness")
            
            # Low contrast (may indicate lack of facial fullness)
            if len(features) > 2 and features[2] < 20:
                risk_factors.append(0.20)
                print("Risk factor: Low facial contrast")
            
            # High edge density (may indicate sunken features)
            if len(features) > 4 and features[4] > 0.02:
                risk_factors.append(0.25)
                print("Risk factor: High edge density (sunken features)")
            
            # Sunken eyes (eye region darker than average)
            if len(features) > 6 and len(features) > 1:
                if features[5] < features[1] * 0.8:
                    risk_factors.append(0.20)
                    print("Risk factor: Sunken eyes detected")
            
            # Hollow cheeks (cheek region analysis)
            if len(features) > 8:
                if features[7] < features[1] * 0.85:  # Cheek mean vs overall mean
                    risk_factors.append(0.25)
                    print("Risk factor: Hollow cheeks detected")
            
            # Poor facial symmetry (may indicate developmental issues)
            if len(features) > 11 and features[11] < 0.3:
                risk_factors.append(0.15)
                print("Risk factor: Poor facial symmetry")
            
            # Calculate weighted risk score
            if risk_factors:
                risk_score = min(sum(risk_factors), 1.0)
                print(f"Rule-based assessment: {len(risk_factors)} risk factors detected")
            else:
                risk_score = 0.1  # Low baseline risk
                print("Rule-based assessment: No significant risk factors detected")
            
            return risk_score
            
        except Exception as e:
            print(f"Error in rule-based assessment: {e}")
            return 0.5
    
    def get_analysis_details(self, image_path):
        """
        Get detailed analysis information for debugging
        
        Args:
            image_path (str): Path to the image
            
        Returns:
            dict: Analysis details and metadata
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {"error": "Could not load image"}
            
            details = {
                "image_path": image_path,
                "image_size": f"{image.shape[1]}x{image.shape[0]}",
                "channels": image.shape[2] if len(image.shape) > 2 else 1,
                "face_detection_available": self.face_cascade is not None,
                "ml_model_available": self.model is not None,
                "analysis_method": "ml_model" if self.model else "rule_based"
            }
            
            # Try face detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if self.face_cascade is not None:
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                details["faces_detected"] = len(faces)
                details["face_coordinates"] = faces.tolist() if len(faces) > 0 else []
            else:
                details["faces_detected"] = "N/A"
                details["face_coordinates"] = []
            
            return details
            
        except Exception as e:
            return {"error": str(e)}
    
    def save_analysis_visualization(self, image_path, output_path=None):
        """
        Save visualization of the face analysis process
        
        Args:
            image_path (str): Input image path
            output_path (str): Output path for visualization (optional)
            
        Returns:
            str: Path to saved visualization or None if failed
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Create a copy for visualization
            vis_image = image.copy()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Draw face detection results
            if self.face_cascade is not None:
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                for (x, y, w, h) in faces:
                    # Draw face rectangle
                    cv2.rectangle(vis_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    # Draw region markers
                    # Eye region
                    eye_y = y + int(h * 0.3)
                    cv2.line(vis_image, (x, eye_y), (x+w, eye_y), (255, 0, 0), 1)
                    
                    # Cheek regions
                    cheek_start_y = y + int(h * 0.3)
                    cheek_end_y = y + int(h * 0.7)
                    left_x = x + int(w * 0.35)
                    right_x = x + int(w * 0.65)
                    cv2.line(vis_image, (left_x, cheek_start_y), (left_x, cheek_end_y), (0, 0, 255), 1)
                    cv2.line(vis_image, (right_x, cheek_start_y), (right_x, cheek_end_y), (0, 0, 255), 1)
                    
                    # Jaw region
                    jaw_y = y + int(h * 0.7)
                    cv2.line(vis_image, (x, jaw_y), (x+w, jaw_y), (255, 255, 0), 1)
            
            # Save visualization
            if output_path is None:
                output_path = image_path.replace('.', '_analysis.')
            
            success = cv2.imwrite(output_path, vis_image)
            return output_path if success else None
            
        except Exception as e:
            print(f"Error creating analysis visualization: {e}")
            return None