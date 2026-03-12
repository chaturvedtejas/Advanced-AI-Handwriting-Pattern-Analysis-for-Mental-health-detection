
import cv2
import numpy as np
import os

class HandwritingFeatureExtractor:
    """
    Extracts numerical features from handwriting images using Computer Vision techniques.
    Designed to approximate the feature space expected by the Darwin dataset models.
    """
    def __init__(self, target_features=80):
        self.target_features = target_features

    def preprocess_image(self, image_path):
        """
        Loads and preprocesses the image for feature extraction.
        Steps: Grayscale -> Gaussian Blur -> Adaptive Thresholding.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
            
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Noise removal
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Adaptive thresholding (binarization)
        # Inverted so writing is white on black background for contour logic
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
                                      
        return gray, thresh

    def extract_features(self, image_path):
        """
        Extracts a feature vector from the image.
        """
        gray, thresh = self.preprocess_image(image_path)
        features = {}
        
        # 1. Stroke Density (Ratio of white pixels to total pixels)
        total_pixels = thresh.size
        white_pixels = cv2.countNonZero(thresh)
        features['stroke_density'] = white_pixels / total_pixels
        
        # 2. Contours Analysis
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        
        if len(contours) > 0:
            areas = [cv2.contourArea(c) for c in contours]
            features['mean_contour_area'] = np.mean(areas)
            features['std_contour_area'] = np.std(areas)
            
            perimeters = [cv2.arcLength(c, True) for c in contours]
            features['mean_perimeter'] = np.mean(perimeters)
        else:
            features['mean_contour_area'] = 0
            features['std_contour_area'] = 0
            features['mean_perimeter'] = 0

        # 3. Writing Slant (Hough Transform estimation)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
        if lines is not None:
            angles = [theta for rho, theta in lines[:, 0]]
            features['mean_slant_angle'] = np.mean(angles)
        else:
            features['mean_slant_angle'] = 0

        # 4. Projection Histograms (Horizontal & Vertical)
        h_proj = np.sum(thresh, axis=1)
        v_proj = np.sum(thresh, axis=0)
        features['h_proj_mean'] = np.mean(h_proj)
        features['h_proj_std'] = np.std(h_proj)
        features['v_proj_mean'] = np.mean(v_proj)
        features['v_proj_std'] = np.std(v_proj)

        # 5. Texture / Intensity Stats
        features['mean_intensity'] = np.mean(gray)
        features['std_intensity'] = np.std(gray)
        
        # 6. Aspect Ratio of Bounding Box
        x, y, w, h = cv2.boundingRect(thresh)
        features['aspect_ratio'] = float(w) / h if h > 0 else 0
        
        # Generate feature vector aligned to target size
        feature_vector = np.array(list(features.values()))
        
        # Padding/Selection Logic
        # We need to match the SelectK80 input requirement.
        # Since we extracted ~12 raw CV features, we need to map/pad them to the 
        # original dataset's feature space size before SelectK80 reduces them.
        # The Darwin dataset likely has many features. We will pad with zeros or
        # repeat valuable features to ensure the vector isn't rejected by the pipeline scaler.
        
        # Ideally, we'd map these to specific columns, but for this hybrid phase,
        # we treat them as a new representation and rely on the robust scaler to handle range differences.
        # IMPORTANT: The pipeline expects a DataFrame with specific column names.
        
        return features, thresh

    def align_to_pipeline(self, raw_features, expected_columns):
        """
        Aligns the extracted raw CV features to the pipeline's expected columns.
        Since CV features != Sensor features, we perform a structural mapping.
        """
        input_data = {col: 0.0 for col in expected_columns}
        
        # Map known proxies
        # Example: 'Air Time' proxy -> inverse of density?
        # For now, we populate the first N columns with our CV data
        # and leave the rest as mean-imputed (0.0 here, scaler handles it).
        
        cv_values = list(raw_features.values())
        for i, col in enumerate(expected_columns):
            if i < len(cv_values):
                input_data[col] = cv_values[i]
            else:
                break
                
        return input_data
