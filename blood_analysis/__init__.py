"""
Blood Analysis Module for Child Nutrition Risk Assessment

This module provides comprehensive blood parameter analysis for detecting
malnutrition indicators in children. Features include:
- Complete Blood Count (CBC) analysis
- Protein and albumin level assessment
- Micronutrient deficiency detection
- Clinical interpretation with severity levels

Author: Child Nutrition Risk Detector Team
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Child Nutrition Risk Detector Team"

# Make classes available at package level
try:
    from .blood_parameters import BloodAnalyzer
    
    __all__ = ['BloodAnalyzer']
    
    print("Blood analysis module loaded successfully")
    
except ImportError as e:
    print(f"Warning: Blood analysis module could not be loaded: {e}")
    print("This may be due to missing dependencies")
    
    # Provide fallback class
    class BloodAnalyzer:
        def __init__(self):
            print("BloodAnalyzer fallback: using default analysis")
        
        def analyze_blood_parameters(self, blood_values):
            print("BloodAnalyzer fallback: returning default score")
            return 0.0
        
        def get_parameter_interpretation(self, blood_values):
            print("BloodAnalyzer fallback: returning empty interpretations")
            return {}
        
        def generate_report(self, blood_values):
            print("BloodAnalyzer fallback: returning basic report")
            return {
                "overall_risk_score": 0.0,
                "risk_category": "Unknown",
                "recommendation": "Blood analysis not available - install required dependencies",
                "parameter_details": {},
                "key_findings": ["Blood analysis module not available"]
            }
    
    __all__ = ['BloodAnalyzer']