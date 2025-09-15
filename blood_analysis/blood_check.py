"""
Blood Parameters Analysis Module

Comprehensive analysis of blood parameters for malnutrition detection in children.
Analyzes Complete Blood Count (CBC) parameters, proteins, and other nutritional markers
to assess malnutrition risk and severity.

Author: Child Nutrition Risk Detector Team
"""

import numpy as np
import traceback
from datetime import datetime


class BloodAnalyzer:
    """
    Analyzes blood parameters for malnutrition indicators in children
    """
    
    def __init__(self):
        """Initialize blood analyzer with reference ranges and weights"""
        
        # Reference ranges for children (age 1-18 years)
        # Format: [severe_low, low, normal_min, normal_max, high, severe_high]
        self.reference_ranges = {
            'hemoglobin': {
                'unit': 'g/dL',
                'ranges': [6.0, 9.0, 11.0, 14.0, 16.0, 18.0],
                'description': 'Hemoglobin concentration',
                'clinical_significance': {
                    'low': 'Iron deficiency anemia, chronic malnutrition',
                    'high': 'Dehydration, rare in malnutrition'
                }
            },
            'rbc_count': {
                'unit': 'million/μL',
                'ranges': [2.5, 3.5, 4.0, 5.5, 6.0, 7.0],
                'description': 'Red Blood Cell count',
                'clinical_significance': {
                    'low': 'Anemia, protein-energy malnutrition',
                    'high': 'Dehydration, polycythemia'
                }
            },
            'wbc_count': {
                'unit': 'thousand/μL',
                'ranges': [2.0, 4.0, 5.0, 15.0, 20.0, 30.0],
                'description': 'White Blood Cell count',
                'clinical_significance': {
                    'low': 'Immune suppression from malnutrition',
                    'high': 'Infection, inflammatory response'
                }
            },
            'platelet_count': {
                'unit': 'thousand/μL',
                'ranges': [50, 100, 150, 450, 600, 800],
                'description': 'Platelet count',
                'clinical_significance': {
                    'low': 'Severe malnutrition, bleeding disorders',
                    'high': 'Reactive thrombocytosis, infection'
                }
            },
            'hematocrit': {
                'unit': '%',
                'ranges': [20, 28, 33, 42, 48, 55],
                'description': 'Percentage of blood volume occupied by RBCs',
                'clinical_significance': {
                    'low': 'Anemia, fluid overload',
                    'high': 'Dehydration, polycythemia'
                }
            },
            'mcv': {
                'unit': 'fL',
                'ranges': [60, 70, 75, 95, 105, 120],
                'description': 'Mean Corpuscular Volume',
                'clinical_significance': {
                    'low': 'Iron deficiency, thalassemia',
                    'high': 'B12/folate deficiency, liver disease'
                }
            },
            'mch': {
                'unit': 'pg',
                'ranges': [18, 22, 25, 35, 38, 45],
                'description': 'Mean Corpuscular Hemoglobin',
                'clinical_significance': {
                    'low': 'Iron deficiency anemia',
                    'high': 'Macrocytic anemia'
                }
            },
            'mchc': {
                'unit': 'g/dL',
                'ranges': [28, 30, 32, 36, 38, 40],
                'description': 'Mean Corpuscular Hemoglobin Concentration',
                'clinical_significance': {
                    'low': 'Iron deficiency, chronic disease',
                    'high': 'Hereditary spherocytosis (rare)'
                }
            },
            'protein': {
                'unit': 'g/dL',
                'ranges': [4.0, 5.5, 6.0, 8.0, 9.0, 11.0],
                'description': 'Total Protein concentration',
                'clinical_significance': {
                    'low': 'Protein-energy malnutrition, liver disease',
                    'high': 'Dehydration, chronic inflammation'
                }
            },
            'albumin': {
                'unit': 'g/dL',
                'ranges': [2.0, 2.8, 3.5, 5.0, 5.5, 6.0],
                'description': 'Albumin concentration',
                'clinical_significance': {
                    'low': 'Severe protein malnutrition, liver dysfunction',
                    'high': 'Dehydration (mild increase only)'
                }
            }
        }
        
        # Clinical importance weights for risk calculation
        self.parameter_weights = {
            'hemoglobin': 0.20,      # Very important for malnutrition
            'rbc_count': 0.15,       # Important for anemia assessment
            'wbc_count': 0.10,       # Important for immune function
            'platelet_count': 0.08,  # Less directly related to nutrition
            'hematocrit': 0.12,      # Important for anemia
            'mcv': 0.08,             # Helps classify anemia type
            'mch': 0.05,             # Supporting parameter
            'mchc': 0.05,            # Supporting parameter
            'protein': 0.12,         # Very important for protein malnutrition
            'albumin': 0.20          # Excellent marker of protein status
        }
        
        # Ensure weights sum to approximately 1.0
        total_weight = sum(self.parameter_weights.values())
        if abs(total_weight - 1.0) > 0.01:
            print(f"Warning: Parameter weights sum to {total_weight}, normalizing...")
            for key in self.parameter_weights:
                self.parameter_weights[key] /= total_weight
        
        print("BloodAnalyzer initialized with clinical reference ranges")
    
    def analyze_blood_parameters(self, blood_values):
        """
        Analyze blood parameters and calculate overall risk score
        
        Args:
            blood_values (list): List of blood parameter values in order:
                [hemoglobin, rbc_count, wbc_count, platelet_count, hematocrit,
                 mcv, mch, mchc, protein, albumin]
        
        Returns:
            float: Overall risk score (0 = low risk, 1 = high risk)
        """
        try:
            if not blood_values or len(blood_values) < 10:
                print(f"Insufficient blood parameters provided: {len(blood_values)}")
                return 0.0
            
            parameter_names = list(self.reference_ranges.keys())
            
            individual_risks = []
            valid_parameters = 0
            
            print("=== BLOOD PARAMETER ANALYSIS ===")
            
            for i, (param_name, value) in enumerate(zip(parameter_names, blood_values)):
                if i >= len(blood_values) or value <= 0:
                    continue
                
                risk_score = self._assess_parameter_risk(param_name, float(value))
                weight = self.parameter_weights[param_name]
                weighted_risk = risk_score * weight
                
                individual_risks.append(weighted_risk)
                valid_parameters += 1
                
                print(f"{param_name}: {value} -> Risk: {risk_score:.3f}, Weighted: {weighted_risk:.3f}")
            
            if not individual_risks:
                print("No valid blood parameters found for analysis")
                return 0.0
            
            # Calculate weighted average risk
            total_risk = sum(individual_risks)
            
            # Apply clinical modifiers
            total_risk = self._apply_clinical_modifiers(blood_values, total_risk)
            
            # Normalize to 0-1 range
            final_risk = min(max(total_risk, 0.0), 1.0)
            
            print(f"Blood analysis: {valid_parameters} parameters analyzed")
            print(f"Overall blood risk score: {final_risk:.3f}")
            
            return final_risk
            
        except Exception as e:
            print(f"Error in blood parameter analysis: {str(e)}")
            print(traceback.format_exc())
            return 0.0
    
    def _assess_parameter_risk(self, parameter_name, value):
        """
        Assess risk for individual blood parameter
        
        Args:
            parameter_name (str): Name of the parameter
            value (float): Parameter value
            
        Returns:
            float: Risk score for this parameter (0-1)
        """
        try:
            ranges = self.reference_ranges[parameter_name]['ranges']
            severe_low, low, normal_min, normal_max, high, severe_high = ranges
            
            # Calculate risk based on position relative to normal range
            if value < severe_low:
                risk = 1.0  # Severe abnormality
            elif value < low:
                risk = 0.8  # Moderate abnormality
            elif value < normal_min:
                risk = 0.5  # Mild abnormality
            elif value <= normal_max:
                risk = 0.1  # Normal range
            elif value <= high:
                risk = 0.3  # Mild elevation (usually less concerning for malnutrition)
            elif value <= severe_high:
                risk = 0.6  # Moderate elevation
            else:
                risk = 0.9  # Severe elevation
            
            # Apply parameter-specific adjustments
            risk = self._apply_parameter_specific_logic(parameter_name, value, risk)
            
            return risk
            
        except Exception as e:
            print(f"Error assessing parameter {parameter_name}: {e}")
            return 0.5
    
    def _apply_parameter_specific_logic(self, parameter_name, value, base_risk):
        """
        Apply parameter-specific clinical logic
        
        Args:
            parameter_name (str): Parameter name
            value (float): Parameter value  
            base_risk (float): Base risk score
            
        Returns:
            float: Adjusted risk score
        """
        # For malnutrition screening, low values are generally more concerning than high values
        
        if parameter_name in ['hemoglobin', 'rbc_count', 'hematocrit', 'protein', 'albumin']:
            # Low values more concerning for these parameters
            ranges = self.reference_ranges[parameter_name]['ranges']
            normal_min = ranges[2]
            
            if value < normal_min:
                # Emphasize low values for key nutrition markers
                base_risk = min(base_risk * 1.2, 1.0)
            elif value > ranges[3]:  # Above normal
                # High values less concerning for malnutrition (may indicate dehydration)
                base_risk = base_risk * 0.7
        
        elif parameter_name == 'wbc_count':
            # Both very low and very high WBC can indicate problems
            ranges = self.reference_ranges[parameter_name]['ranges']
            if value < ranges[1]:  # Very low
                base_risk = min(base_risk * 1.3, 1.0)  # Immune suppression concerning
            elif value > ranges[4]:  # Very high
                base_risk = min(base_risk * 1.1, 1.0)  # May indicate infection
        
        elif parameter_name in ['mcv', 'mch', 'mchc']:
            # RBC indices - low values suggest iron deficiency
            ranges = self.reference_ranges[parameter_name]['ranges']
            if value < ranges[2]:
                base_risk = min(base_risk * 1.1, 1.0)
        
        return base_risk
    
    def _apply_clinical_modifiers(self, blood_values, base_risk):
        """
        Apply clinical pattern modifiers to risk score
        
        Args:
            blood_values (list): All blood parameter values
            base_risk (float): Base calculated risk
            
        Returns:
            float: Modified risk score
        """
        try:
            modifiers = []
            
            # Check for patterns consistent with specific malnutrition types
            
            # Iron deficiency pattern: Low Hgb, low MCV, low MCH
            if (len(blood_values) >= 7 and 
                blood_values[0] > 0 and blood_values[5] > 0 and blood_values[6] > 0):
                
                hgb_low = blood_values[0] < 11.0
                mcv_low = blood_values[5] < 80.0
                mch_low = blood_values[6] < 27.0
                
                if hgb_low and mcv_low and mch_low:
                    modifiers.append(0.15)  # Iron deficiency pattern
                    print("Clinical pattern: Iron deficiency anemia detected")
            
            # Protein malnutrition pattern: Low albumin + low total protein
            if (len(blood_values) >= 10 and 
                blood_values[8] > 0 and blood_values[9] > 0):
                
                protein_low = blood_values[8] < 6.0
                albumin_very_low = blood_values[9] < 3.0
                
                if protein_low and albumin_very_low:
                    modifiers.append(0.20)  # Severe protein malnutrition
                    print("Clinical pattern: Severe protein malnutrition detected")
                elif albumin_very_low:
                    modifiers.append(0.10)  # Moderate protein malnutrition
                    print("Clinical pattern: Moderate protein malnutrition detected")
            
            # Severe anemia with normal RBC indices (possible chronic disease)
            if (len(blood_values) >= 6 and blood_values[0] > 0 and blood_values[5] > 0):
                severe_anemia = blood_values[0] < 8.0
                normal_mcv = 80 <= blood_values[5] <= 100
                
                if severe_anemia and normal_mcv:
                    modifiers.append(0.10)  # Chronic disease anemia
                    print("Clinical pattern: Anemia of chronic disease suspected")
            
            # Multiple parameter abnormalities (systemic malnutrition)
            abnormal_count = 0
            param_names = list(self.reference_ranges.keys())
            
            for i, value in enumerate(blood_values[:10]):
                if value > 0 and i < len(param_names):
                    param_risk = self._assess_parameter_risk(param_names[i], value)
                    if param_risk > 0.5:
                        abnormal_count += 1
            
            if abnormal_count >= 4:
                modifiers.append(0.15)  # Multiple abnormalities
                print(f"Clinical pattern: Multiple abnormalities ({abnormal_count}) detected")
            elif abnormal_count >= 2:
                modifiers.append(0.05)  # Some abnormalities
            
            # Apply modifiers
            total_modifier = sum(modifiers)
            adjusted_risk = base_risk + total_modifier
            
            print(f"Clinical modifiers applied: +{total_modifier:.3f}")
            
            return min(adjusted_risk, 1.0)
            
        except Exception as e:
            print(f"Error applying clinical modifiers: {e}")
            return base_risk
    
    def get_parameter_interpretation(self, blood_values):
        """
        Get detailed interpretation for each blood parameter
        
        Args:
            blood_values (list): List of blood parameter values
            
        Returns:
            dict: Detailed interpretations for each parameter
        """
        try:
            if not blood_values or len(blood_values) < 10:
                return {}
            
            parameter_names = list(self.reference_ranges.keys())
            interpretations = {}
            
            for i, (param_name, value) in enumerate(zip(parameter_names, blood_values)):
                if i >= len(blood_values) or value <= 0:
                    continue
                
                ranges = self.reference_ranges[param_name]['ranges']
                severe_low, low, normal_min, normal_max, high, severe_high = ranges
                
                # Determine status
                if value < severe_low:
                    status = "Severely Low"
                    severity = "Critical"
                elif value < low:
                    status = "Low"
                    severity = "Moderate"
                elif value < normal_min:
                    status = "Below Normal"
                    severity = "Mild"
                elif value <= normal_max:
                    status = "Normal"
                    severity = "None"
                elif value <= high:
                    status = "Above Normal"
                    severity = "Mild"
                elif value <= severe_high:
                    status = "High"
                    severity = "Moderate"
                else:
                    status = "Severely High"
                    severity = "Critical"
                
                # Get clinical significance
                ref_info = self.reference_ranges[param_name]
                if status in ["Severely Low", "Low", "Below Normal"]:
                    clinical_sig = ref_info['clinical_significance']['low']
                elif status in ["Above Normal", "High", "Severely High"]:
                    clinical_sig = ref_info['clinical_significance']['high']
                else:
                    clinical_sig = "Within normal range"
                
                interpretations[param_name.replace('_', ' ').title()] = {
                    'value': f"{value} {ref_info['unit']}",
                    'normal_range': f"{normal_min}-{normal_max} {ref_info['unit']}",
                    'status': status,
                    'severity': severity,
                    'clinical_significance': clinical_sig,
                    'description': ref_info['description']
                }
            
            return interpretations
            
        except Exception as e:
            print(f"Error creating parameter interpretations: {e}")
            return {}
    
    def generate_report(self, blood_values):
        """
        Generate comprehensive blood analysis report
        
        Args:
            blood_values (list): List of blood parameter values
            
        Returns:
            dict: Comprehensive analysis report
        """
        try:
            overall_risk = self.analyze_blood_parameters(blood_values)
            interpretations = self.get_parameter_interpretation(blood_values)
            
            # Determine risk category
            if overall_risk < 0.3:
                risk_category = "Low Risk"
                recommendation = "Blood parameters appear normal. Continue regular monitoring."
            elif overall_risk < 0.6:
                risk_category = "Moderate Risk"
                recommendation = "Some concerning blood parameters. Consider nutritional assessment and follow-up testing in 1-2 months."
            else:
                risk_category = "High Risk"
                recommendation = "Significant blood abnormalities detected. Immediate nutritional intervention and medical evaluation recommended."
            
            # Identify key findings
            key_findings = []
            param_names = list(self.reference_ranges.keys())
            
            for i, value in enumerate(blood_values[:10]):
                if value > 0 and i < len(param_names):
                    param_name = param_names[i]
                    ranges = self.reference_ranges[param_name]['ranges']
                    
                    if value < ranges[1]:  # Severely low or low
                        key_findings.append(f"Low {param_name.replace('_', ' ')}: {value}")
                    elif value > ranges[4]:  # High or severely high
                        key_findings.append(f"High {param_name.replace('_', ' ')}: {value}")
            
            if not key_findings:
                key_findings = ["No significant abnormalities detected"]
            
            report = {
                "analysis_timestamp": datetime.now().isoformat(),
                "overall_risk_score": round(overall_risk, 3),
                "risk_category": risk_category,
                "recommendation": recommendation,
                "parameter_details": interpretations,
                "key_findings": key_findings,
                "clinical_patterns": self._identify_clinical_patterns(blood_values),
                "follow_up_suggestions": self._get_follow_up_suggestions(overall_risk, interpretations)
            }
            
            return report
            
        except Exception as e:
            print(f"Error generating blood analysis report: {e}")
            return {
                "error": str(e),
                "analysis_timestamp": datetime.now().isoformat()
            }
    
    def _identify_clinical_patterns(self, blood_values):
        """Identify specific clinical patterns in blood work"""
        patterns = []
        
        try:
            if len(blood_values) >= 10:
                # Iron deficiency anemia
                if (blood_values[0] > 0 and blood_values[5] > 0 and blood_values[6] > 0):
                    if blood_values[0] < 11.0 and blood_values[5] < 80.0 and blood_values[6] < 27.0:
                        patterns.append("Iron deficiency anemia pattern")
                
                # Protein-energy malnutrition
                if blood_values[8] > 0 and blood_values[9] > 0:
                    if blood_values[8] < 6.0 and blood_values[9] < 3.5:
                        patterns.append("Protein-energy malnutrition pattern")
                
                # Chronic malnutrition
                abnormal_nutrition_markers = 0
                if blood_values[0] < 10.5: abnormal_nutrition_markers += 1  # Low Hgb
                if blood_values[8] < 6.5: abnormal_nutrition_markers += 1   # Low protein
                if blood_values[9] < 3.5: abnormal_nutrition_markers += 1   # Low albumin
                
                if abnormal_nutrition_markers >= 2:
                    patterns.append("Chronic malnutrition pattern")
            
            if not patterns:
                patterns.append("No specific clinical patterns identified")
            
            return patterns
            
        except Exception as e:
            print(f"Error identifying clinical patterns: {e}")
            return ["Pattern analysis unavailable"]
    
    def _get_follow_up_suggestions(self, risk_score, interpretations):
        """Generate follow-up suggestions based on analysis"""
        suggestions = []
        
        try:
            if risk_score < 0.3:
                suggestions.extend([
                    "Continue routine monitoring",
                    "Maintain balanced nutrition",
                    "Follow standard pediatric care schedule"
                ])
            elif risk_score < 0.6:
                suggestions.extend([
                    "Repeat blood work in 1-2 months",
                    "Consider nutritional counseling",
                    "Monitor growth parameters closely",
                    "Assess dietary intake and supplement if needed"
                ])
            else:
                suggestions.extend([
                    "Immediate medical evaluation required",
                    "Consider referral to pediatric hematologist",
                    "Nutritional rehabilitation program",
                    "Weekly monitoring until improvement",
                    "Investigate underlying causes"
                ])
            
            # Add specific suggestions based on abnormal parameters
            for param, details in interpretations.items():
                if details.get('severity') in ['Moderate', 'Critical']:
                    param_lower = param.lower()
                    if 'hemoglobin' in param_lower or 'rbc' in param_lower:
                        if 'Iron supplementation evaluation' not in suggestions:
                            suggestions.append('Iron supplementation evaluation')
                    elif 'albumin' in param_lower or 'protein' in param_lower:
                        if 'Protein intake assessment' not in suggestions:
                            suggestions.append('Protein intake assessment')
                    elif 'wbc' in param_lower:
                        if 'Infection screening' not in suggestions:
                            suggestions.append('Infection screening')
            
            return suggestions[:8]  # Limit to 8 suggestions
            
        except Exception as e:
            print(f"Error generating follow-up suggestions: {e}")
            return ["Follow-up suggestions unavailable"]