"""
Image Processing Module for Child Nutrition Risk Assessment

This module provides advanced image analysis capabilities for:
- Facial malnutrition indicator detection
- Growth chart digitization and analysis
- Medical image preprocessing utilities

Author: Child Nutrition Risk Detector Team
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Child Nutrition Risk Detector Team"

# Make classes available at package level
try:
    from .face_analyzer import FaceAnalyzer
    from .growth_chart_analyzer import GrowthChartAnalyzer
    from .image_utils import validate_image, preprocess_medical_image, enhance_image_contrast, get_image_info, create_thumbnail
    
    __all__ = [
        'FaceAnalyzer', 
        'GrowthChartAnalyzer', 
        'validate_image', 
        'preprocess_medical_image',
        'enhance_image_contrast',
        'get_image_info',
        'create_thumbnail'
    ]
    
    print("Image processing modules loaded successfully")
    
except ImportError as e:
    print(f"Warning: Some image processing modules could not be loaded: {e}")
    print("This may be due to missing dependencies (OpenCV, PIL, etc.)")
    
    # Provide fallback classes
    class FaceAnalyzer:
        def analyze_face(self, image_path):
            print("FaceAnalyzer fallback: returning default score")
            return 0.0
    
    class GrowthChartAnalyzer:
        def analyze_chart(self, image_path):
            print("GrowthChartAnalyzer fallback: returning default score")
            return 0.0
    
    def validate_image(image_path, max_size=(1024, 1024)):
        print("validate_image fallback: assuming valid")
        return True
    
    def preprocess_medical_image(image_path):
        print("preprocess_medical_image fallback: returning None")
        return None
    
    def enhance_image_contrast(image_path, output_path=None):
        print("enhance_image_contrast fallback: no processing")
        return True
    
    def get_image_info(image_path):
        print("get_image_info fallback: returning basic info")
        return {"error": "Image processing not available"}
    
    def create_thumbnail(image_path, thumbnail_path, size=(150, 150)):
        print("create_thumbnail fallback: no thumbnail created")
        return True
    
    __all__ = [
        'FaceAnalyzer', 
        'GrowthChartAnalyzer', 
        'validate_image', 
        'preprocess_medical_image',
        'enhance_image_contrast',
        'get_image_info',
        'create_thumbnail'
    ]