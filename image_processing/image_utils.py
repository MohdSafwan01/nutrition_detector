"""
Image Utilities Module

Common image processing utilities for the Child Nutrition Risk Detector.
Provides functions for:
- Image validation and preprocessing
- Medical image enhancement
- Thumbnail generation
- Image format conversions

Author: Child Nutrition Risk Detector Team
"""

import cv2
import numpy as np
import os
import traceback
from datetime import datetime

# Try to import PIL for advanced image processing
try:
    from PIL import Image, ImageEnhance, ImageFilter
    PIL_AVAILABLE = True
    print("PIL available for advanced image processing")
except ImportError:
    print("Warning: PIL not available. Some image processing features will be limited.")
    PIL_AVAILABLE = False


def validate_image(image_path, max_size=(1024, 1024), max_file_size_mb=16):
    """
    Validate and optionally resize image if needed
    
    Args:
        image_path (str): Path to the image file
        max_size (tuple): Maximum allowed size (width, height)
        max_file_size_mb (int): Maximum file size in MB
    
    Returns:
        bool: True if image is valid and processed, False otherwise
    """
    try:
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return False
        
        # Check file size
        file_size_mb = os.path.getsize(image_path) / (1024 * 1024)
        if file_size_mb > max_file_size_mb:
            print(f"File too large: {file_size_mb:.2f}MB > {max_file_size_mb}MB")
            return False
        
        # Try to open with OpenCV first
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not read image with OpenCV: {image_path}")
            return False
        
        height, width = image.shape[:2]
        print(f"Image validation - Size: {width}x{height}, File size: {file_size_mb:.2f}MB")
        
        # Check if resize is needed
        if width > max_size[0] or height > max_size[1]:
            print(f"Image needs resizing from {width}x{height} to fit {max_size}")
            
            if PIL_AVAILABLE:
                # Use PIL for better quality resizing
                pil_image = Image.open(image_path)
                pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                # Save resized image
                try:
                    pil_image.save(image_path, optimize=True, quality=85)
                    print("Image resized and saved successfully")
                except Exception as e:
                    print(f"Error saving resized image: {e}")
                    return False
            else:
                # Use OpenCV for resizing
                scale = min(max_size[0]/width, max_size[1]/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                
                resized = cv2.resize(image, (new_width, new_height), 
                                   interpolation=cv2.INTER_LANCZOS4)
                
                success = cv2.imwrite(image_path, resized, 
                                    [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not success:
                    print("Failed to save resized image")
                    return False
        
        return True
        
    except Exception as e:
        print(f"Image validation failed: {e}")
        print(traceback.format_exc())
        return False


def preprocess_medical_image(image_path, enhance_contrast=True, reduce_noise=True):
    """
    Common preprocessing for medical images
    
    Args:
        image_path (str): Path to the image file
        enhance_contrast (bool): Whether to enhance contrast
        reduce_noise (bool): Whether to reduce noise
    
    Returns:
        numpy.ndarray: Preprocessed image array or None if failed
    """
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
        
        print(f"Preprocessing medical image: {image_path}")
        
        # Convert to RGB for consistency (OpenCV uses BGR by default)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Reduce noise if requested
        if reduce_noise:
            # Apply bilateral filter to reduce noise while preserving edges
            image_rgb = cv2.bilateralFilter(image_rgb, 9, 75, 75)
        
        # Enhance contrast if requested
        if enhance_contrast:
            # Convert to LAB color space for better contrast enhancement
            lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            
            # Convert back to RGB
            image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Normalize to 0-1 range
        preprocessed = image_rgb.astype(np.float32) / 255.0
        
        print("Medical image preprocessing completed successfully")
        return preprocessed
        
    except Exception as e:
        print(f"Medical image preprocessing error: {e}")
        print(traceback.format_exc())
        return None


def enhance_image_contrast(image_path, output_path=None, method='clahe'):
    """
    Enhance image contrast using various methods
    
    Args:
        image_path (str): Path to input image
        output_path (str): Path to save enhanced image (optional)
        method (str): Enhancement method ('clahe', 'histogram', 'gamma')
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return False
        
        print(f"Enhancing contrast using method: {method}")
        
        if method == 'clahe':
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
        elif method == 'histogram':
            # Histogram equalization
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            
        elif method == 'gamma':
            # Gamma correction
            gamma = 0.7  # Adjust gamma value
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255
                            for i in np.arange(0, 256)]).astype("uint8")
            enhanced = cv2.LUT(image, table)
            
        else:
            print(f"Unknown enhancement method: {method}")
            return False
        
        # Save enhanced image
        save_path = output_path if output_path else image_path
        success = cv2.imwrite(save_path, enhanced, 
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        if success:
            print(f"Enhanced image saved to: {save_path}")
        else:
            print("Failed to save enhanced image")
        
        return success
        
    except Exception as e:
        print(f"Contrast enhancement error: {e}")
        print(traceback.format_exc())
        return False


def get_image_info(image_path):
    """
    Get comprehensive information about an image
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        dict: Image information or error details
    """
    try:
        if not os.path.exists(image_path):
            return {"error": "File not found"}
        
        # Get file stats
        file_stats = os.stat(image_path)
        file_size = file_stats.st_size
        modification_time = datetime.fromtimestamp(file_stats.st_mtime)
        
        # Get file extension and format
        file_ext = os.path.splitext(image_path)[1].lower()
        
        info = {
            "file_path": image_path,
            "file_name": os.path.basename(image_path),
            "file_extension": file_ext,
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "modification_time": modification_time.isoformat(),
            "analysis_timestamp": datetime.now().isoformat()
        }
        
        # Try to get image dimensions with OpenCV
        image = cv2.imread(image_path)
        if image is not None:
            height, width = image.shape[:2]
            channels = image.shape[2] if len(image.shape) > 2 else 1
            
            info.update({
                "width": width,
                "height": height,
                "channels": channels,
                "aspect_ratio": round(width / height, 2),
                "total_pixels": width * height,
                "color_space": "BGR" if channels == 3 else "Grayscale",
                "opencv_readable": True
            })
            
            # Calculate basic image statistics
            if channels == 3:
                mean_color = np.mean(image, axis=(0, 1))
                info["mean_bgr"] = [round(float(x), 2) for x in mean_color]
            
            mean_intensity = np.mean(image)
            std_intensity = np.std(image)
            info.update({
                "mean_intensity": round(float(mean_intensity), 2),
                "std_intensity": round(float(std_intensity), 2),
                "brightness_level": "bright" if mean_intensity > 150 else "medium" if mean_intensity > 100 else "dark"
            })
        else:
            info["opencv_readable"] = False
            
        # Try to get additional info with PIL if available
        if PIL_AVAILABLE:
            try:
                pil_image = Image.open(image_path)
                info.update({
                    "pil_format": pil_image.format,
                    "pil_mode": pil_image.mode,
                    "has_transparency": pil_image.mode in ('RGBA', 'LA') or 'transparency' in pil_image.info
                })
                
                # Get EXIF data if available
                if hasattr(pil_image, '_getexif') and pil_image._getexif():
                    info["has_exif"] = True
                else:
                    info["has_exif"] = False
                    
            except Exception as e:
                info["pil_error"] = str(e)
        
        return info
        
    except Exception as e:
        return {
            "error": str(e),
            "file_path": image_path,
            "analysis_timestamp": datetime.now().isoformat()
        }


def create_thumbnail(image_path, thumbnail_path, size=(150, 150), quality=85):
    """
    Create a thumbnail of an image
    
    Args:
        image_path (str): Path to original image
        thumbnail_path (str): Path to save thumbnail
        size (tuple): Thumbnail size (width, height)
        quality (int): JPEG quality (1-100)
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        if not os.path.exists(image_path):
            print(f"Source image not found: {image_path}")
            return False
        
        print(f"Creating thumbnail: {size[0]}x{size[1]} from {image_path}")
        
        if PIL_AVAILABLE:
            # Use PIL for better quality thumbnails
            image = Image.open(image_path)
            
            # Convert to RGB if necessary
            if image.mode in ('RGBA', 'P'):
                image = image.convert('RGB')
            
            # Create thumbnail maintaining aspect ratio
            image.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Save thumbnail
            image.save(thumbnail_path, 'JPEG', quality=quality, optimize=True)
            
        else:
            # Use OpenCV fallback
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not load image with OpenCV: {image_path}")
                return False
            
            # Calculate resize dimensions maintaining aspect ratio
            height, width = image.shape[:2]
            scale = min(size[0]/width, size[1]/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # Resize image
            thumbnail = cv2.resize(image, (new_width, new_height), 
                                 interpolation=cv2.INTER_LANCZOS4)
            
            # Save thumbnail
            success = cv2.imwrite(thumbnail_path, thumbnail, 
                                [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not success:
                print("Failed to save thumbnail with OpenCV")
                return False
        
        print(f"Thumbnail created successfully: {thumbnail_path}")
        return True
        
    except Exception as e:
        print(f"Thumbnail creation error: {e}")
        print(traceback.format_exc())
        return False


def convert_image_format(input_path, output_path, target_format='JPEG', quality=90):
    """
    Convert image to different format
    
    Args:
        input_path (str): Path to input image
        output_path (str): Path to output image
        target_format (str): Target format ('JPEG', 'PNG', 'WEBP', etc.)
        quality (int): Quality for lossy formats (1-100)
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        if not PIL_AVAILABLE:
            print("PIL not available for format conversion")
            return False
        
        image = Image.open(input_path)
        
        # Handle transparency for JPEG conversion
        if target_format.upper() == 'JPEG' and image.mode in ('RGBA', 'P'):
            # Create white background
            background = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'P':
                image = image.convert('RGBA')
            background.paste(image, mask=image.split()[-1] if image.mode == 'RGBA' else None)
            image = background
        
        # Save in target format
        save_kwargs = {'format': target_format.upper()}
        if target_format.upper() in ('JPEG', 'WEBP'):
            save_kwargs['quality'] = quality
            save_kwargs['optimize'] = True
        
        image.save(output_path, **save_kwargs)
        print(f"Image converted to {target_format}: {output_path}")
        return True
        
    except Exception as e:
        print(f"Format conversion error: {e}")
        return False


def detect_image_blur(image_path, threshold=100.0):
    """
    Detect if an image is blurry using Laplacian variance
    
    Args:
        image_path (str): Path to the image
        threshold (float): Blur threshold (lower = more blur)
    
    Returns:
        dict: Blur detection results
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {"error": "Could not load image"}
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        is_blurry = laplacian_var < threshold
        
        return {
            "blur_score": round(float(laplacian_var), 2),
            "is_blurry": is_blurry,
            "threshold": threshold,
            "quality": "poor" if laplacian_var < 50 else "fair" if laplacian_var < 100 else "good"
        }
        
    except Exception as e:
        return {"error": str(e)}


def extract_image_colors(image_path, num_colors=5):
    """
    Extract dominant colors from an image
    
    Args:
        image_path (str): Path to the image
        num_colors (int): Number of dominant colors to extract
    
    Returns:
        dict: Color analysis results
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {"error": "Could not load image"}
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Reshape for k-means
        data = image_rgb.reshape((-1, 3))
        data = np.float32(data)
        
        # Apply k-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert centers to int and create color palette
        centers = np.uint8(centers)
        
        # Calculate color percentages
        unique_labels, counts = np.unique(labels, return_counts=True)
        percentages = counts / len(labels) * 100
        
        colors_info = []
        for i, (center, percentage) in enumerate(zip(centers, percentages)):
            colors_info.append({
                "color_rgb": center.tolist(),
                "color_hex": "#{:02x}{:02x}{:02x}".format(center[0], center[1], center[2]),
                "percentage": round(float(percentage), 2)
            })
        
        # Sort by percentage
        colors_info.sort(key=lambda x: x["percentage"], reverse=True)
        
        return {
            "dominant_colors": colors_info,
            "num_colors_extracted": len(colors_info)
        }
        
    except Exception as e:
        return {"error": str(e)}


def batch_process_images(input_dir, output_dir, operation="resize", **kwargs):
    """
    Batch process multiple images in a directory
    
    Args:
        input_dir (str): Input directory path
        output_dir (str): Output directory path
        operation (str): Operation to perform ('resize', 'enhance', 'thumbnail')
        **kwargs: Additional arguments for the operation
    
    Returns:
        dict: Processing results
    """
    try:
        if not os.path.exists(input_dir):
            return {"error": "Input directory not found"}
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
        image_files = [f for f in os.listdir(input_dir) 
                      if os.path.splitext(f.lower())[1] in image_extensions]
        
        if not image_files:
            return {"error": "No image files found in input directory"}
        
        results = {
            "total_files": len(image_files),
            "processed": 0,
            "failed": 0,
            "details": []
        }
        
        for filename in image_files:
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            try:
                if operation == "resize":
                    size = kwargs.get("size", (800, 600))
                    success = resize_image(input_path, output_path, size)
                elif operation == "enhance":
                    method = kwargs.get("method", "clahe")
                    success = enhance_image_contrast(input_path, output_path, method)
                elif operation == "thumbnail":
                    size = kwargs.get("size", (150, 150))
                    success = create_thumbnail(input_path, output_path, size)
                else:
                    success = False
                
                if success:
                    results["processed"] += 1
                else:
                    results["failed"] += 1
                
                results["details"].append({
                    "filename": filename,
                    "success": success
                })
                
            except Exception as e:
                results["failed"] += 1
                results["details"].append({
                    "filename": filename,
                    "success": False,
                    "error": str(e)
                })
        
        return results
        
    except Exception as e:
        return {"error": str(e)}


def resize_image(input_path, output_path, size=(800, 600), maintain_aspect=True):
    """
    Resize an image to specified dimensions
    
    Args:
        input_path (str): Path to input image
        output_path (str): Path to output image
        size (tuple): Target size (width, height)
        maintain_aspect (bool): Whether to maintain aspect ratio
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        image = cv2.imread(input_path)
        if image is None:
            return False
        
        height, width = image.shape[:2]
        
        if maintain_aspect:
            # Calculate scale to fit within target size
            scale = min(size[0]/width, size[1]/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
        else:
            new_width, new_height = size
        
        # Resize image
        resized = cv2.resize(image, (new_width, new_height), 
                           interpolation=cv2.INTER_LANCZOS4)
        
        # Save resized image
        success = cv2.imwrite(output_path, resized, 
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        return success
        
    except Exception as e:
        print(f"Resize error: {e}")
        return False