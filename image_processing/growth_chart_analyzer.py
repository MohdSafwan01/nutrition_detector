"""
Growth Chart Analysis Module

This module analyzes growth chart images to extract measurements and assess
nutritional status based on growth patterns. Features include:
- OCR text extraction from chart images
- Visual analysis of growth curves
- WHO growth standard comparisons
- Growth velocity assessment

Author: Child Nutrition Risk Detector Team
"""

import cv2
import numpy as np
import os
import re
import traceback
from datetime import datetime

# Try to import pytesseract for OCR
try:
    import pytesseract
    OCR_AVAILABLE = True
    print("Tesseract OCR available for growth chart text extraction")
except ImportError:
    print("Warning: pytesseract not available. Growth chart text extraction will be limited.")
    OCR_AVAILABLE = False

# Try to import PIL for image processing
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    print("Warning: PIL not available. Some image processing features may be limited.")
    PIL_AVAILABLE = False


class GrowthChartAnalyzer:
    """
    Analyzes growth chart images for nutritional assessment
    """
    
    def __init__(self):
        """Initialize growth chart analyzer"""
        
        # WHO growth chart reference values (simplified - age in months)
        self.who_weight_standards = {
            # Boys weight-for-age (kg) - [severe, moderate, normal, high]
            'boys_weight': {
                12: [7.0, 8.5, 10.0, 13.0],   # 1 year
                24: [9.0, 10.5, 12.2, 15.5],  # 2 years
                36: [11.0, 12.5, 14.3, 18.0], # 3 years
                48: [13.0, 14.5, 16.3, 20.5], # 4 years
                60: [15.0, 16.5, 18.3, 23.0]  # 5 years
            },
            # Girls weight-for-age (kg)
            'girls_weight': {
                12: [6.5, 8.0, 9.5, 12.5],
                24: [8.5, 10.0, 11.5, 14.8],
                36: [10.5, 12.0, 13.9, 17.5],
                48: [12.5, 14.0, 15.9, 20.0],
                60: [14.5, 16.0, 18.0, 22.5]
            }
        }
        
        # Height standards (cm)
        self.who_height_standards = {
            'boys_height': {
                12: [70, 74, 76, 82],
                24: [82, 86, 87, 93],
                36: [89, 93, 95, 102],
                48: [96, 100, 103, 110],
                60: [103, 107, 110, 117]
            },
            'girls_height': {
                12: [69, 73, 75, 81],
                24: [81, 85, 86, 92],
                36: [88, 92, 94, 101],
                48: [95, 99, 102, 109],
                60: [102, 106, 109, 116]
            }
        }
        
        print("GrowthChartAnalyzer initialized with WHO standards")
    
    def analyze_chart(self, image_path):
        """
        Analyze growth chart image and return risk assessment
        
        Args:
            image_path (str): Path to growth chart image
            
        Returns:
            float: Risk score between 0 (healthy growth) and 1 (concerning growth)
        """
        try:
            # Validate image path
            if not os.path.exists(image_path):
                print(f"Error: Growth chart image not found: {image_path}")
                return 0.5
            
            # Load and validate image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not load growth chart image: {image_path}")
                return 0.5
            
            print(f"Analyzing growth chart: {image_path}")
            print(f"Image dimensions: {image.shape}")
            
            # Preprocess image for analysis
            processed_image = self._preprocess_chart_image(image)
            
            # Try text extraction if OCR is available
            measurements = {}
            if OCR_AVAILABLE:
                try:
                    measurements = self._extract_measurements_ocr(processed_image)
                    print(f"OCR extracted measurements: {measurements}")
                except Exception as e:
                    print(f"OCR extraction failed: {e}")
            
            # If OCR found meaningful data, use it for assessment
            if self._has_valid_measurements(measurements):
                risk_score = self._assess_risk_from_measurements(measurements)
                print(f"Risk assessment from measurements: {risk_score:.3f}")
            else:
                # Fallback to visual analysis
                risk_score = self._visual_chart_analysis(processed_image)
                print(f"Risk assessment from visual analysis: {risk_score:.3f}")
            
            # Ensure score is in valid range
            final_score = min(max(risk_score, 0), 1)
            print(f"Final growth chart analysis score: {final_score:.3f}")
            
            return final_score
            
        except Exception as e:
            print(f"Error in growth chart analysis: {str(e)}")
            print(traceback.format_exc())
            return 0.5
    
    def _preprocess_chart_image(self, image):
        """
        Preprocess growth chart image for better analysis
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            numpy.ndarray: Preprocessed image
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Enhance contrast using CLAHE
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(blurred)
            
            # Apply adaptive thresholding for better text recognition
            thresh = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # Morphological operations to clean up
            kernel = np.ones((2, 2), np.uint8)
            processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            return processed
            
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return image
    
    def _extract_measurements_ocr(self, processed_image):
        """
        Extract measurements from growth chart using OCR
        
        Args:
            processed_image (numpy.ndarray): Preprocessed image
            
        Returns:
            dict: Extracted measurements
        """
        if not OCR_AVAILABLE:
            return {}
        
        measurements = {
            'weights': [],
            'heights': [],
            'ages': [],
            'dates': []
        }
        
        try:
            # Extract text from image
            text = pytesseract.image_to_string(processed_image, config='--psm 6')
            print(f"OCR extracted text sample: {text[:200]}...")
            
            # Parse weight measurements
            weight_patterns = [
                r'(\d+\.?\d*)\s*kg',
                r'(\d+\.?\d*)\s*g(?:ram)?s?',
                r'weight[:\s]*(\d+\.?\d*)',
                r'wt[:\s]*(\d+\.?\d*)'
            ]
            
            for pattern in weight_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        weight = float(match)
                        # Convert grams to kg if needed
                        if weight > 100:  # Assume grams if > 100
                            weight = weight / 1000
                        if 1 <= weight <= 50:  # Reasonable weight range for children
                            measurements['weights'].append(weight)
                    except ValueError:
                        continue
            
            # Parse height measurements  
            height_patterns = [
                r'(\d+\.?\d*)\s*cm',
                r'(\d+\.?\d*)\s*m(?:eter)?s?',
                r'height[:\s]*(\d+\.?\d*)',
                r'ht[:\s]*(\d+\.?\d*)'
            ]
            
            for pattern in height_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        height = float(match)
                        # Convert meters to cm if needed
                        if height < 3:  # Assume meters if < 3
                            height = height * 100
                        if 40 <= height <= 200:  # Reasonable height range
                            measurements['heights'].append(height)
                    except ValueError:
                        continue
            
            # Parse age measurements
            age_patterns = [
                r'(\d+)\s*(?:month|mon|mo)s?',
                r'(\d+)\s*(?:year|yr)s?',
                r'age[:\s]*(\d+)',
                r'(\d+)\s*m(?!\s*[kg])'  # months but not meters/kg
            ]
            
            for i, pattern in enumerate(age_patterns):
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        age = int(match)
                        # Convert years to months if needed (for first two patterns)
                        if i == 1 and age <= 18:  # Years pattern
                            age = age * 12
                        if 0 <= age <= 216:  # 0-18 years in months
                            measurements['ages'].append(age)
                    except ValueError:
                        continue
            
            # Parse dates
            date_patterns = [
                r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                r'(\d{2,4}[/-]\d{1,2}[/-]\d{1,2})'
            ]
            
            for pattern in date_patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    measurements['dates'].append(match)
            
            # Remove duplicates and sort
            for key in ['weights', 'heights', 'ages']:
                if measurements[key]:
                    measurements[key] = sorted(list(set(measurements[key])))
            
            return measurements
            
        except Exception as e:
            print(f"Error in OCR extraction: {e}")
            return {}
    
    def _has_valid_measurements(self, measurements):
        """
        Check if measurements contain valid data
        
        Args:
            measurements (dict): Extracted measurements
            
        Returns:
            bool: True if measurements are valid and useful
        """
        return (len(measurements.get('weights', [])) > 0 or 
                len(measurements.get('heights', [])) > 0) and \
               len(measurements.get('ages', [])) > 0
    
    def _assess_risk_from_measurements(self, measurements):
        """
        Assess nutritional risk based on extracted measurements
        
        Args:
            measurements (dict): Extracted measurements
            
        Returns:
            float: Risk score based on measurements
        """
        risk_factors = []
        
        try:
            weights = measurements.get('weights', [])
            heights = measurements.get('heights', [])
            ages = measurements.get('ages', [])
            
            if not ages:
                return 0.5  # No age data to compare
            
            # Analyze weight-for-age if weight data available
            if weights:
                weight_risk = self._assess_weight_for_age(weights, ages)
                risk_factors.append(weight_risk * 0.6)  # Weight is very important
                print(f"Weight-for-age risk: {weight_risk:.3f}")
            
            # Analyze height-for-age if height data available
            if heights:
                height_risk = self._assess_height_for_age(heights, ages)
                risk_factors.append(height_risk * 0.4)  # Height is important for chronic malnutrition
                print(f"Height-for-age risk: {height_risk:.3f}")
            
            # Analyze growth velocity if multiple measurements
            if len(weights) > 1 or len(heights) > 1:
                velocity_risk = self._assess_growth_velocity(weights, heights, ages)
                risk_factors.append(velocity_risk * 0.3)  # Growth pattern is important
                print(f"Growth velocity risk: {velocity_risk:.3f}")
            
            # Calculate overall risk
            if risk_factors:
                overall_risk = min(sum(risk_factors), 1.0)
            else:
                overall_risk = 0.5  # Default moderate risk if no clear assessment
            
            return overall_risk
            
        except Exception as e:
            print(f"Error assessing risk from measurements: {e}")
            return 0.5
    
    def _assess_weight_for_age(self, weights, ages):
        """Assess weight-for-age risk"""
        try:
            if not weights or not ages:
                return 0.5
            
            # Use the most recent or average weight and age
            current_weight = weights[-1] if len(weights) == 1 else np.mean(weights)
            current_age = ages[-1] if len(ages) == 1 else np.mean(ages)
            
            # Find closest age in WHO standards
            closest_age = min(self.who_weight_standards['boys_weight'].keys(), 
                            key=lambda x: abs(x - current_age))
            
            # Use boys standards as default (could be improved with gender detection)
            standards = self.who_weight_standards['boys_weight'][closest_age]
            severe_threshold, moderate_threshold, normal_threshold, high_threshold = standards
            
            if current_weight < severe_threshold:
                return 0.9  # Severe underweight
            elif current_weight < moderate_threshold:
                return 0.7  # Moderate underweight
            elif current_weight < normal_threshold:
                return 0.4  # Mild underweight
            else:
                return 0.1  # Normal or above
                
        except Exception as e:
            print(f"Error in weight-for-age assessment: {e}")
            return 0.5
    
    def _assess_height_for_age(self, heights, ages):
        """Assess height-for-age risk"""
        try:
            if not heights or not ages:
                return 0.5
            
            current_height = heights[-1] if len(heights) == 1 else np.mean(heights)
            current_age = ages[-1] if len(ages) == 1 else np.mean(ages)
            
            # Find closest age in WHO standards
            closest_age = min(self.who_height_standards['boys_height'].keys(), 
                            key=lambda x: abs(x - current_age))
            
            standards = self.who_height_standards['boys_height'][closest_age]
            severe_threshold, moderate_threshold, normal_threshold, high_threshold = standards
            
            if current_height < severe_threshold:
                return 0.8  # Severe stunting
            elif current_height < moderate_threshold:
                return 0.6  # Moderate stunting
            elif current_height < normal_threshold:
                return 0.3  # Mild stunting
            else:
                return 0.1  # Normal or above
                
        except Exception as e:
            print(f"Error in height-for-age assessment: {e}")
            return 0.5
    
    def _assess_growth_velocity(self, weights, heights, ages):
        """Assess growth velocity patterns"""
        try:
            risk_score = 0.0
            
            # Assess weight velocity
            if len(weights) > 1 and len(ages) > 1:
                weight_velocity = (weights[-1] - weights[0]) / max(1, (ages[-1] - ages[0]))
                if weight_velocity <= 0:  # No weight gain or loss
                    risk_score += 0.4
                    print("Poor weight velocity detected")
                elif weight_velocity < 0.1:  # Very slow weight gain
                    risk_score += 0.2
                    print("Slow weight velocity detected")
            
            # Assess height velocity
            if len(heights) > 1 and len(ages) > 1:
                height_velocity = (heights[-1] - heights[0]) / max(1, (ages[-1] - ages[0]))
                if height_velocity <= 0:  # No height gain
                    risk_score += 0.3
                    print("Poor height velocity detected")
                elif height_velocity < 0.5:  # Very slow height gain
                    risk_score += 0.15
                    print("Slow height velocity detected")
            
            return min(risk_score, 1.0)
            
        except Exception as e:
            print(f"Error assessing growth velocity: {e}")
            return 0.0
    
    def _visual_chart_analysis(self, processed_image):
        """
        Analyze growth chart visually when OCR fails
        
        Args:
            processed_image (numpy.ndarray): Preprocessed image
            
        Returns:
            float: Risk score based on visual analysis
        """
        try:
            # Detect lines in the image (growth curves)
            lines = cv2.HoughLinesP(
                processed_image, 1, np.pi/180, threshold=50, 
                minLineLength=30, maxLineGap=10
            )
            
            if lines is not None and len(lines) > 0:
                risk_score = self._analyze_curve_patterns(lines, processed_image)
            else:
                # Fallback: analyze general image characteristics
                risk_score = self._analyze_general_characteristics(processed_image)
            
            print(f"Visual analysis completed. Lines detected: {len(lines) if lines is not None else 0}")
            return risk_score
            
        except Exception as e:
            print(f"Error in visual analysis: {e}")
            return 0.5
    
    def _analyze_curve_patterns(self, lines, image):
        """Analyze detected line patterns"""
        try:
            line_positions = []
            line_slopes = []
            
            height, width = image.shape
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate relative position (0 = top, 1 = bottom)
                avg_y = (y1 + y2) / 2
                relative_pos = avg_y / height
                line_positions.append(relative_pos)
                
                # Calculate slope
                if x2 != x1:
                    slope = abs((y2 - y1) / (x2 - x1))
                    line_slopes.append(slope)
            
            risk_score = 0.0
            
            # Analyze line positions
            if line_positions:
                mean_position = np.mean(line_positions)
                # Lines in lower part of chart may indicate low growth
                if mean_position > 0.7:
                    risk_score += 0.4
                    print("Growth curves in lower region detected")
                elif mean_position > 0.5:
                    risk_score += 0.2
            
            # Analyze slopes
            if line_slopes:
                mean_slope = np.mean(line_slopes)
                # Very flat lines might indicate poor growth
                if mean_slope < 0.1:
                    risk_score += 0.3
                    print("Flat growth curves detected")
                elif mean_slope < 0.3:
                    risk_score += 0.15
            
            return min(risk_score, 1.0)
            
        except Exception as e:
            print(f"Error analyzing curve patterns: {e}")
            return 0.5
    
    def _analyze_general_characteristics(self, image):
        """Analyze general image characteristics when no clear patterns found"""
        try:
            height, width = image.shape
            
            # Check concentration of dark pixels in different regions
            lower_third = image[int(height*2/3):, :]
            middle_third = image[int(height/3):int(height*2/3), :]
            upper_third = image[:int(height/3), :]
            
            # Calculate dark pixel ratios
            lower_dark_ratio = np.sum(lower_third < 128) / lower_third.size
            middle_dark_ratio = np.sum(middle_third < 128) / middle_third.size
            upper_dark_ratio = np.sum(upper_third < 128) / upper_third.size
            
            # If more content in lower region, might indicate low measurements
            if lower_dark_ratio > middle_dark_ratio and lower_dark_ratio > upper_dark_ratio:
                if lower_dark_ratio > 0.3:
                    return 0.6  # Higher risk
                else:
                    return 0.4  # Moderate risk
            else:
                return 0.3  # Lower risk
                
        except Exception as e:
            print(f"Error in general characteristics analysis: {e}")
            return 0.5
    
    def get_analysis_details(self, image_path):
        """
        Get detailed analysis information for debugging
        
        Args:
            image_path (str): Path to the growth chart image
            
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
                "ocr_available": OCR_AVAILABLE,
                "analysis_methods": ["visual_analysis"],
                "timestamp": datetime.now().isoformat()
            }
            
            if OCR_AVAILABLE:
                details["analysis_methods"].append("ocr_text_extraction")
            
            # Try to get some basic analysis
            processed = self._preprocess_chart_image(image)
            
            # Count detected lines
            lines = cv2.HoughLinesP(
                processed, 1, np.pi/180, threshold=50, 
                minLineLength=30, maxLineGap=10
            )
            details["lines_detected"] = len(lines) if lines is not None else 0
            
            # Try OCR if available
            if OCR_AVAILABLE:
                try:
                    text_sample = pytesseract.image_to_string(processed)[:100]
                    details["ocr_text_sample"] = text_sample
                except:
                    details["ocr_text_sample"] = "OCR extraction failed"
            
            return details
            
        except Exception as e:
            return {"error": str(e)}
    
    def save_analysis_visualization(self, image_path, output_path=None):
        """
        Save visualization of the growth chart analysis
        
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
            
            # Create visualization
            vis_image = image.copy()
            processed = self._preprocess_chart_image(image)
            
            # Detect and draw lines
            lines = cv2.HoughLinesP(
                processed, 1, np.pi/180, threshold=50, 
                minLineLength=30, maxLineGap=10
            )
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    cv2.line(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw analysis regions
            height, width = vis_image.shape[:2]
            
            # Draw horizontal thirds
            third_1 = height // 3
            third_2 = 2 * height // 3
            
            cv2.line(vis_image, (0, third_1), (width, third_1), (255, 0, 0), 1)
            cv2.line(vis_image, (0, third_2), (width, third_2), (255, 0, 0), 1)
            
            # Add text labels
            cv2.putText(vis_image, "Upper Region", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(vis_image, "Middle Region", (10, third_1 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(vis_image, "Lower Region", (10, third_2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Save visualization
            if output_path is None:
                output_path = image_path.replace('.', '_growth_analysis.')
            
            success = cv2.imwrite(output_path, vis_image)
            return output_path if success else None
            
        except Exception as e:
            print(f"Error creating growth chart visualization: {e}")
            return None