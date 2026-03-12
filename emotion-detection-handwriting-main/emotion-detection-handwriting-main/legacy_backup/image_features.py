"""
Extract handwriting features from static images (PNG, JPG, etc.)
Improved version with better stroke detection and feature estimation.
"""

import numpy as np
from PIL import Image
try:
    import cv2
except ImportError:
    cv2 = None
try:
    from skimage import morphology, measure, filters
except ImportError:
    morphology = None
    measure = None
    filters = None
from scipy import ndimage


def preprocess_image(image):
    """Preprocess image for handwriting analysis with improved techniques"""
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required. Install with: pip install opencv-python")
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # Invert if background is dark (handwriting should be white on black)
    if np.mean(gray) > 127:
        gray = 255 - gray
    
    # Use adaptive thresholding for better results with varying lighting
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Denoise with morphological operations
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    return binary


def extract_strokes_improved(binary_image):
    """Improved stroke extraction using multiple techniques"""
    if morphology is None or measure is None:
        raise ImportError("scikit-image is required. Install with: pip install scikit-image")
    
    # Remove very small noise
    cleaned = morphology.remove_small_objects(binary_image > 0, min_size=30)
    
    if np.sum(cleaned) == 0:
        return np.zeros_like(cleaned), 0, []
    
    # Method 1: Use contours (better for connected handwriting)
    contours, _ = cv2.findContours(
        (cleaned * 255).astype(np.uint8), 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Filter contours by area and perimeter
    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        # Keep contours that are reasonable size and not too circular (noise)
        if area > 50 and perimeter > 20:
            # Calculate circularity (4*pi*area/perimeter^2)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                # Reject very circular objects (likely noise)
                if circularity < 0.7:
                    valid_contours.append(contour)
    
    # Method 2: Also use skeletonization for fine details
    skeleton = morphology.skeletonize(cleaned)
    
    # Combine both methods: use contours for main strokes, skeleton for details
    # Count distinct writing segments from contours
    num_contour_segments = len(valid_contours)
    
    # Count from skeleton (but merge nearby segments)
    labeled_skeleton, num_skeleton_segments = measure.label(
        skeleton, connectivity=2, return_num=True
    )
    skeleton_props = measure.regionprops(labeled_skeleton)
    
    # Filter skeleton segments
    filtered_skeleton = [prop for prop in skeleton_props if prop.area >= 15]
    
    # Use the average of both methods, weighted towards contours (more reliable)
    # Contours give better stroke count for connected writing
    # Skeleton gives better count for disconnected writing
    if num_contour_segments > 0:
        # Prefer contours but consider skeleton
        estimated_strokes = int((num_contour_segments * 0.7) + (len(filtered_skeleton) * 0.3))
    else:
        estimated_strokes = len(filtered_skeleton)
    
    # Additional heuristic: analyze writing density
    # More dense writing = more strokes per area
    writing_pixels = np.sum(cleaned)
    image_area = cleaned.shape[0] * cleaned.shape[1]
    density = writing_pixels / image_area if image_area > 0 else 0
    
    # Adjust stroke count based on density
    # Typical handwriting density: 0.1-0.3 (10-30% of page is writing)
    if density > 0.3:
        # Very dense writing, might have more strokes
        estimated_strokes = int(estimated_strokes * 1.2)
    elif density < 0.05:
        # Sparse writing, fewer strokes
        estimated_strokes = int(estimated_strokes * 0.8)
    
    # Clamp to reasonable range
    estimated_strokes = max(5, min(estimated_strokes, 30))
    
    # Calculate stroke properties from contours for better feature estimation
    stroke_props = []
    for contour in valid_contours:
        area = cv2.contourArea(contour)
        if area > 50:
            # Create a simple regionprop-like object
            class SimpleProp:
                def __init__(self, area_val):
                    self.area = area_val
            stroke_props.append(SimpleProp(area))
    
    return skeleton, estimated_strokes, stroke_props


def estimate_writing_time_features_improved(stroke_props, num_strokes, image_area):
    """
    Improved time estimation based on better stroke analysis.
    Uses more realistic models based on actual handwriting research.
    """
    if num_strokes == 0:
        return 2.0, 3.0, 5.0, 1.0
    
    # Normalize stroke count to realistic range (8-22 for typical writing)
    # Most handwriting samples have 10-20 strokes for a paragraph
    if num_strokes > 25:
        # Very high stroke count - likely over-detection
        # Scale down more aggressively
        normalized_strokes = 18 + (num_strokes - 25) * 0.15
        normalized_strokes = min(normalized_strokes, 22)
    elif num_strokes > 20:
        # High but reasonable
        normalized_strokes = 15 + (num_strokes - 20) * 0.6
        normalized_strokes = min(normalized_strokes, 20)
    elif num_strokes < 5:
        normalized_strokes = 10  # Minimum for reasonable writing
    else:
        normalized_strokes = num_strokes
    
    # Calculate writing characteristics
    if len(stroke_props) > 0:
        total_stroke_area = sum(prop.area for prop in stroke_props)
        avg_stroke_area = total_stroke_area / len(stroke_props)
        
        # Estimate stroke length from area (approximate)
        # Average stroke width is ~3-5 pixels, so length ≈ area / 4
        avg_stroke_length = avg_stroke_area / 4.0
    else:
        avg_stroke_length = 50  # Default reasonable value
    
    # Paper time estimation (more realistic)
    # Research shows: average writing speed ~0.15-0.25 seconds per stroke
    # Longer strokes take more time
    base_time_per_stroke = 0.20  # seconds
    
    # Adjust for stroke complexity
    # Longer strokes = more time
    length_factor = min(avg_stroke_length / 100.0, 1.5)  # Normalize to reasonable range
    
    paper_time = normalized_strokes * base_time_per_stroke * (1 + length_factor * 0.3)
    
    # Clamp to realistic range (2-8 seconds for typical writing)
    paper_time = max(2.0, min(paper_time, 8.0))
    
    # Air time estimation (more realistic)
    # Research shows: average pause between strokes ~0.08-0.15 seconds
    # Fewer strokes = longer pauses (thinking time)
    pause_base = 0.12  # seconds per stroke
    
    # Adjust for writing style
    # More strokes = shorter pauses (faster writing)
    if normalized_strokes > 15:
        pause_per_stroke = pause_base * 0.9  # Faster writing
    else:
        pause_per_stroke = pause_base * 1.1  # More deliberate writing
    
    air_time = normalized_strokes * pause_per_stroke
    
    # Clamp to realistic range (1-5 seconds)
    air_time = max(1.0, min(air_time, 5.0))
    
    # Total time
    total_time = paper_time + air_time
    
    # Clamp total time (3-12 seconds for typical writing)
    total_time = max(3.0, min(total_time, 12.0))
    
    return paper_time, total_time, int(normalized_strokes), air_time


def extract_features_from_image(image_path_or_array):
    """
    Extract handwriting features from an image file or array.
    Improved version with better accuracy.
    """
    # Load image
    if isinstance(image_path_or_array, str):
        img = np.array(Image.open(image_path_or_array))
    else:
        img = image_path_or_array
    
    # Preprocess
    binary = preprocess_image(img)
    
    # Extract strokes using improved method
    skeleton, num_strokes, stroke_props = extract_strokes_improved(binary)
    
    # Calculate image area
    image_area = binary.shape[0] * binary.shape[1]
    
    # Estimate time-based features using improved method
    paper_time, total_time, num_strokes_count, air_time = estimate_writing_time_features_improved(
        stroke_props, num_strokes, image_area
    )
    
    # Ensure minimum values
    paper_time = max(paper_time, 1.0)
    total_time = max(total_time, 2.0)
    air_time = max(air_time, 0.5)
    num_strokes_count = max(num_strokes_count, 5)
    
    features = {
        "Air Time (seconds)": round(air_time, 2),
        "Paper Time (seconds)": round(paper_time, 2),
        "Total Time (seconds)": round(total_time, 2),
        "Number of on-paper strokes": int(num_strokes_count)
    }
    
    return features, binary, skeleton


def extract_features_from_image_pil(pil_image):
    """Extract features from PIL Image object"""
    img_array = np.array(pil_image)
    features, binary, skeleton = extract_features_from_image(img_array)
    return features
