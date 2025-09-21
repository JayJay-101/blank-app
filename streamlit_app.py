import streamlit as st
import cv2
import numpy as np
from PIL import Image
import json
import pandas as pd
from io import BytesIO
import zipfile
import math

# Streamlit page configuration for a wider layout and custom icon
st.set_page_config(
    page_title="Advanced OMR Scanner",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Predefined solution sets for Set A and Set B
PREDEFINED_SOLUTION_SETS = {
    'A': {
        'PYTHON': ['a', 'c', 'c', 'c', 'c', 'a', 'c', 'c', 'b', 'c', 'a', 'a', 'd', 'a', 'b', 'a', 'c', 'd', 'a', 'b'],
        'DATA ANALYSIS': ['a', 'd', 'b', 'a', 'c', 'b', 'a', 'b', 'd', 'c', 'c', 'a', 'b', 'c', 'a', 'b', 'd', 'b', 'a', 'b'],
        'MySQL': ['c', 'c', 'c', 'b', 'b', 'a', 'c', 'b', 'd', 'a', 'c', 'b', 'c', 'c', 'a', 'b', 'b', 'a', 'a', 'b'],
        'POWER BI': ['b', 'c', 'a', 'b', 'c', 'b', 'b', 'c', 'c', 'b', 'b', 'b', 'd', 'b', 'a', 'b', 'b', 'b', 'b', 'b'],
        'Adv STATS': ['a', 'b', 'c', 'b', 'b', 'b', 'b', 'b', 'a', 'b', 'c', 'b', 'c', 'b', 'b', 'b', 'c', 'a', 'b', 'c']
    },
    'B': {
        'PYTHON': ['a', 'b', 'd', 'b', 'b', 'd', 'c', 'c', 'a', 'c', 'a', 'b', 'd', 'c', 'c', 'a', 'c', 'b', 'd', 'c'],
        'DATA ANALYSIS': ['a', 'a', 'b', 'a', 'b', 'a', 'b', 'b', 'c', 'c', 'b', 'c', 'b', 'c', 'a', 'a', 'a', 'b', 'b', 'a'],
        'MySQL': ['b', 'a', 'd', 'b', 'c', 'b', 'b', 'b', 'b', 'b', 'c', 'a', 'c', 'a', 'c', 'c', 'b', 'a', 'b', 'c'],
        'POWER BI': ['b', 'b', 'b', 'd', 'c', 'b', 'b', 'a', 'b', 'b', 'b', 'c', 'a', 'd', 'b', 'b', 'd', 'a', 'b', 'a'],
        'Adv STATS': ['b', 'c', 'b', 'a', 'c', 'b', 'b', 'a', 'b', 'd', 'c', 'd', 'b', 'b', 'b', 'c', 'c', 'b', 'b', 'c']
    }
}

# Initialize session state
if 'active_assessment_set' not in st.session_state:
    st.session_state.active_assessment_set = 'A'
if 'template_landmarks' not in st.session_state:
    st.session_state.template_landmarks = None

def transform_solution_structure(assessment_set_key):
    """Convert the list format solution reference to Q1, Q2, etc. format"""
    restructured_solutions = {}
    item_number = 1
    
    # Process each subject in order
    subject_areas = ['PYTHON', 'DATA ANALYSIS', 'MySQL', 'POWER BI', 'Adv STATS']
    for subject_area in subject_areas:
        if subject_area in PREDEFINED_SOLUTION_SETS[assessment_set_key]:
            for solution_choice in PREDEFINED_SOLUTION_SETS[assessment_set_key][subject_area]:
                restructured_solutions[f"Q{item_number}"] = solution_choice.upper()
                item_number += 1
    
    return restructured_solutions

def create_standard_layout():
    """Generate a standard layout structure for OMR bubble positions"""
    layout_structure = {}
    item_number = 1
    
    # Standard OMR layout: 5 columns of 20 questions each
    # Each question has 4 options (A, B, C, D) arranged horizontally
    
    initial_x_coordinate = 50  # Starting X coordinate
    initial_y_coordinate = 250  # Starting Y coordinate
    circle_diameter = 20  # Bubble diameter
    horizontal_option_spacing = 30  # Horizontal spacing between options
    vertical_item_spacing = 25  # Vertical spacing between questions
    horizontal_column_spacing = 150  # Horizontal spacing between columns
    
    for column_index in range(5):  # 5 columns
        for row_index in range(20):  # 20 questions per column
            if item_number <= 100:
                base_x_position = initial_x_coordinate + column_index * horizontal_column_spacing
                base_y_position = initial_y_coordinate + row_index * vertical_item_spacing
                
                # Create bubble coordinates for A, B, C, D
                circle_coordinates = []
                for option_index in range(4):
                    x_position = base_x_position + option_index * horizontal_option_spacing
                    y_position = base_y_position
                    circle_coordinates.append((x_position, y_position, circle_diameter, circle_diameter))
                
                layout_structure[f"Q{item_number}"] = circle_coordinates
                item_number += 1
    
    return layout_structure

def improve_visual_clarity(input_image_data):
    """Enhanced visual quality improvement using OpenCV"""
    try:
        # Convert to grayscale format if needed
        if len(input_image_data.shape) == 3:
            grayscale_matrix = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY)
        else:
            grayscale_matrix = input_image_data.copy()
        
        # 1. Advanced noise reduction processing
        noise_reduced_image = cv2.bilateralFilter(grayscale_matrix, 9, 75, 75)
        
        # 2. Morphological operations for cleanup
        structural_element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morphologically_cleaned = cv2.morphologyEx(noise_reduced_image, cv2.MORPH_CLOSE, structural_element)
        
        # 3. Adaptive sharpening enhancement
        gaussian_blurred = cv2.GaussianBlur(morphologically_cleaned, (0, 0), 1.0)
        sharpened_result = cv2.addWeighted(morphologically_cleaned, 1.5, gaussian_blurred, -0.5, 0)
        
        # 4. Enhance contrast using CLAHE algorithm
        contrast_enhancer = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        final_enhanced_image = contrast_enhancer.apply(sharpened_result)
        
        return final_enhanced_image
    except Exception as processing_error:
        return cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data

def extract_landmark_points(input_image_data):
    """Detect and extract key landmark points from OMR sheet for alignment purposes"""
    try:
        grayscale_matrix = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data
        
        # Use ORB detector for robust landmark detection
        feature_detector = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
        
        # Detect keypoints and feature descriptors
        detected_keypoints, feature_descriptors = feature_detector.detectAndCompute(grayscale_matrix, None)
        
        # Also detect corners using goodFeaturesToTrack for additional reference landmarks
        corner_coordinates = cv2.goodFeaturesToTrack(grayscale_matrix, maxCorners=100, qualityLevel=0.01, 
                                        minDistance=10, blockSize=3)
        
        # Convert corner coordinates to keypoint objects
        corner_keypoint_list = []
        if corner_coordinates is not None:
            for corner_point in corner_coordinates:
                x_coord, y_coord = corner_point.ravel()
                corner_keypoint_list.append(cv2.KeyPoint(x_coord, y_coord, 7))
        
        return detected_keypoints, feature_descriptors, corner_keypoint_list, grayscale_matrix
    except Exception as processing_error:
        return [], None, [], grayscale_matrix

def synchronize_using_landmarks(reference_image_data, target_image_data, template_landmarks=None):
    """Align target document with reference template using landmark matching"""
    try:
        # Get landmark points from both assessment sheets
        if template_landmarks is None:
            ref_keypoints, ref_descriptors, ref_corners, ref_grayscale = extract_landmark_points(reference_image_data)
        else:
            ref_keypoints, ref_descriptors, ref_corners, ref_grayscale = template_landmarks
            
        target_keypoints, target_descriptors, target_corners, target_grayscale = extract_landmark_points(target_image_data)
        
        if ref_descriptors is None or target_descriptors is None or len(ref_descriptors) < 10 or len(target_descriptors) < 10:
            return target_image_data, None, "Insufficient landmark points detected"
        
        # Match landmark points using FLANN matcher algorithm
        FLANN_INDEX_LSH = 6
        flann_index_parameters = dict(algorithm=FLANN_INDEX_LSH,
                           table_number=6,
                           key_size=12,
                           multi_probe_level=1)
        flann_search_parameters = dict(checks=50)
        
        feature_matcher = cv2.FlannBasedMatcher(flann_index_parameters, flann_search_parameters)
        potential_matches = feature_matcher.knnMatch(ref_descriptors, target_descriptors, k=2)
        
        # Filter validated matches using Lowe's ratio test algorithm
        validated_matches = []
        for match_pair in potential_matches:
            if len(match_pair) == 2:
                primary_match, secondary_match = match_pair
                if primary_match.distance < 0.7 * secondary_match.distance:
                    validated_matches.append(primary_match)
        
        if len(validated_matches) < 10:
            return target_image_data, None, f"Insufficient validated matches: {len(validated_matches)}"
        
        # Extract matched coordinate points
        reference_points = np.float32([ref_keypoints[match.queryIdx].pt for match in validated_matches]).reshape(-1, 1, 2)
        target_points = np.float32([target_keypoints[match.trainIdx].pt for match in validated_matches]).reshape(-1, 1, 2)
        
        # Find homography transformation matrix
        transformation_matrix, inlier_mask = cv2.findHomography(target_points, reference_points, 
                                            cv2.RANSAC, 5.0)
        
        if transformation_matrix is None:
            return target_image_data, None, "Could not compute transformation matrix"
        
        # Apply geometric transformation
        image_height, image_width = ref_grayscale.shape
        aligned_result = cv2.warpPerspective(target_image_data, transformation_matrix, (image_width, image_height))
        
        return aligned_result, transformation_matrix, f"Successfully synchronized using {len(validated_matches)} landmark matches"
        
    except Exception as processing_error:
        return target_image_data, None, f"Synchronization failed: {str(processing_error)}"

def identify_and_fix_orientation(input_image_data):
    """Detect rotation using line detection - improved analytical method"""
    try:
        grayscale_matrix = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data
        
        # Preprocess for better line detection accuracy
        gaussian_blur = cv2.GaussianBlur(grayscale_matrix, (3, 3), 0)
        edge_detection = cv2.Canny(gaussian_blur, 50, 150, apertureSize=3)
        
        # Use probabilistic Hough transform for better analytical results
        detected_lines = cv2.HoughLinesP(edge_detection, 1, np.pi/180, threshold=80, 
                              minLineLength=100, maxLineGap=10)
        
        angle_measurements = []
        if detected_lines is not None:
            for line_segment in detected_lines:
                x1_coord, y1_coord, x2_coord, y2_coord = line_segment[0]
                calculated_angle = math.atan2(y2_coord - y1_coord, x2_coord - x1_coord) * 180 / np.pi
                
                # Normalize calculated angle to [-45, 45] range
                if calculated_angle > 45:
                    calculated_angle -= 90
                elif calculated_angle < -45:
                    calculated_angle += 90
                
                # Only consider significant angle measurements
                if abs(calculated_angle) > 0.5:
                    angle_measurements.append(calculated_angle)
        
        if len(angle_measurements) > 5:  # Need sufficient lines for reliable estimation
            # Use median to avoid outlier measurements
            final_rotation_angle = np.median(angle_measurements)
            
            if abs(final_rotation_angle) > 0.5:
                # Rotate input image data
                (img_height, img_width) = input_image_data.shape[:2]
                rotation_center = (img_width // 2, img_height // 2)
                rotation_matrix = cv2.getRotationMatrix2D(rotation_center, -final_rotation_angle, 1.0)
                rotated_image = cv2.warpAffine(input_image_data, rotation_matrix, (img_width, img_height), flags=cv2.INTER_LINEAR, 
                                       borderMode=cv2.BORDER_REPLICATE)
                return rotated_image, final_rotation_angle
        
        return input_image_data, 0
        
    except Exception as processing_error:
        return input_image_data, 0

def locate_boundary_edges(input_image_data):
    """Advanced document boundary detection and isolation"""
    try:
        grayscale_matrix = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data
        
        # Multiple preprocessing approaches for boundary detection
        # Method 1: Standard threshold processing
        gaussian_blur_1 = cv2.GaussianBlur(grayscale_matrix, (5, 5), 0)
        _, otsu_threshold = cv2.threshold(gaussian_blur_1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Method 2: Adaptive threshold processing
        adaptive_threshold = cv2.adaptiveThreshold(grayscale_matrix, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        
        # Combine both threshold methods
        combined_threshold = cv2.bitwise_and(otsu_threshold, adaptive_threshold)
        
        # Morphological operations for cleanup processing
        morphological_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        morphologically_cleaned = cv2.morphologyEx(combined_threshold, cv2.MORPH_CLOSE, morphological_kernel)
        
        # Find document boundary contours
        detected_contours, _ = cv2.findContours(morphologically_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not detected_contours:
            return input_image_data
        
        # Find the largest boundary contour
        largest_contour = max(detected_contours, key=cv2.contourArea)
        
        # Check if it's large enough to be the document boundary
        total_image_area = grayscale_matrix.shape[0] * grayscale_matrix.shape[1]
        contour_area = cv2.contourArea(largest_contour)
        
        if contour_area > total_image_area * 0.1:  # At least 10% of total image area
            # Approximate boundary contour
            arc_length = 0.02 * cv2.arcLength(largest_contour, True)
            approximated_contour = cv2.approxPolyDP(largest_contour, arc_length, True)
            
            # If we have 4 corner points, apply perspective correction
            if len(approximated_contour) == 4:
                return execute_perspective_correction(input_image_data, approximated_contour.reshape(4, 2))
        
        return input_image_data
        
    except Exception as processing_error:
        return input_image_data

def execute_perspective_correction(input_image_data, corner_points):
    """Apply four-point perspective transformation correction"""
    try:
        # Order corner points: top-left, top-right, bottom-right, bottom-left
        def order_corner_points(point_coordinates):
            ordered_rectangle = np.zeros((4, 2), dtype="float32")
            
            coordinate_sum = point_coordinates.sum(axis=1)
            coordinate_difference = np.diff(point_coordinates, axis=1)
            
            ordered_rectangle[0] = point_coordinates[np.argmin(coordinate_sum)]      # top-left corner
            ordered_rectangle[2] = point_coordinates[np.argmax(coordinate_sum)]      # bottom-right corner
            ordered_rectangle[1] = point_coordinates[np.argmin(coordinate_difference)]   # top-right corner
            ordered_rectangle[3] = point_coordinates[np.argmax(coordinate_difference)]   # bottom-left corner
            
            return ordered_rectangle
        
        ordered_corners = order_corner_points(corner_points)
        (top_left, top_right, bottom_right, bottom_left) = ordered_corners
        
        # Calculate dimensions of new corrected image
        bottom_width = np.sqrt(((bottom_right[0] - bottom_left[0]) ** 2) + ((bottom_right[1] - bottom_left[1]) ** 2))
        top_width = np.sqrt(((top_right[0] - top_left[0]) ** 2) + ((top_right[1] - top_left[1]) ** 2))
        maximum_width = max(int(bottom_width), int(top_width))
        
        right_height = np.sqrt(((top_right[0] - bottom_right[0]) ** 2) + ((top_right[1] - bottom_right[1]) ** 2))
        left_height = np.sqrt(((top_left[0] - bottom_left[0]) ** 2) + ((top_left[1] - bottom_left[1]) ** 2))
        maximum_height = max(int(right_height), int(left_height))
        
        # Validate calculated dimensions
        if maximum_width < 100 or maximum_height < 100:
            return input_image_data
        
        # Define destination corner points
        destination_corners = np.array([
            [0, 0],
            [maximum_width - 1, 0],
            [maximum_width - 1, maximum_height - 1],
            [0, maximum_height - 1]], dtype="float32")
        
        # Compute perspective transformation matrix and warp
        perspective_matrix = cv2.getPerspectiveTransform(ordered_corners, destination_corners)
        perspective_corrected = cv2.warpPerspective(input_image_data, perspective_matrix, (maximum_width, maximum_height))
        
        return perspective_corrected
        
    except Exception as processing_error:
        return input_image_data

def execute_enhanced_preprocessing(input_image_data, apply_visual_enhancement=True, fix_orientation_errors=True, 
                            locate_document_boundaries=True, synchronize_with_template=False, 
                            template_landmarks=None):
    """Advanced OpenCV-based preprocessing pipeline system"""
    try:
        processed_image = input_image_data.copy()
        enhancement_operations = []
        synchronization_details = None
        
        # 1. Document boundary detection and cropping operations
        if locate_document_boundaries:
            processed_image = locate_boundary_edges(processed_image)
            enhancement_operations.append("Document Detection")
        
        # 2. Rotation correction using line detection algorithms
        orientation_adjustment = 0
        if fix_orientation_errors:
            processed_image, orientation_adjustment = identify_and_fix_orientation(processed_image)
            if abs(orientation_adjustment) > 0.5:
                enhancement_operations.append(f"Rotation: {orientation_adjustment:.1f}°")
        
        # 3. Feature-based alignment with template reference (if template_landmarks available)
        if synchronize_with_template and template_landmarks is not None:
            aligned_image, transformation_matrix, alignment_message = synchronize_using_landmarks(
                None, processed_image, template_landmarks)
            if transformation_matrix is not None:
                processed_image = aligned_image
                enhancement_operations.append("Feature Alignment")
                synchronization_details = alignment_message
        
        # 4. Visual quality enhancement processing
        if apply_visual_enhancement:
            enhanced_grayscale = improve_visual_clarity(processed_image)
            enhancement_operations.append("Quality Enhancement")
        else:
            enhanced_grayscale = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY) if len(processed_image.shape) == 3 else processed_image
        
        return processed_image, enhanced_grayscale, enhancement_operations, synchronization_details
        
    except Exception as processing_error:
        # Fallback to basic processing operations
        fallback_grayscale = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data
        return input_image_data, fallback_grayscale, ["Basic Processing (Advanced failed)"], None

def execute_basic_preprocessing(input_image_data):
    """Simple preprocessing for circular marker detection"""
    grayscale_matrix = cv2.cvtColor(input_image_data, cv2.COLOR_BGR2GRAY) if len(input_image_data.shape) == 3 else input_image_data
    gaussian_blurred = cv2.GaussianBlur(grayscale_matrix, (5, 5), 0)
    _, binary_threshold_image = cv2.threshold(gaussian_blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return grayscale_matrix, binary_threshold_image

def locate_circular_markers(binary_threshold_image, minimum_circle_size=100, maximum_circle_size=5000):
    """Detect circular markers - simple and effective approach"""
    detected_contours, _ = cv2.findContours(binary_threshold_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected_circles = []
    for contour_element in detected_contours:
        contour_area = cv2.contourArea(contour_element)
        if minimum_circle_size < contour_area < maximum_circle_size:
            x_coord, y_coord, width_dimension, height_dimension = cv2.boundingRect(contour_element)
            aspect_ratio = width_dimension / float(height_dimension)
            
            # Basic circular shape validation check
            if 0.75 < aspect_ratio < 1.35:
                detected_circles.append((x_coord, y_coord, width_dimension, height_dimension, contour_area))
    
    return detected_circles

def structure_marker_layout(detected_circles, choices_per_item=4):
    """Organize circular markers into questions and options - simple row-based approach"""
    if not detected_circles:
        return {}
    
    # Sort circular markers by Y coordinate (top to bottom), then by X coordinate (left to right)
    spatially_sorted_circles = sorted(detected_circles, key=lambda circle: (circle[1], circle[0]))
    
    # Group circular markers into rows based on similar Y coordinates
    organized_rows = []
    if spatially_sorted_circles:
        current_row_group = [spatially_sorted_circles[0]]
        current_y_reference = spatially_sorted_circles[0][1]
        
        for circle_element in spatially_sorted_circles[1:]:
            x_pos, y_pos, width_val, height_val, area_val = circle_element
            # If Y coordinate is close to current row (within circle height), add to current row group
            if abs(y_pos - current_y_reference) <= height_val * 0.8:
                current_row_group.append(circle_element)
            else:
                # Start new row group
                organized_rows.append(current_row_group)
                current_row_group = [circle_element]
                current_y_reference = y_pos
        
        # Don't forget the last row group
        organized_rows.append(current_row_group)
    
    # Filter rows to only keep those with reasonable number of circular markers
    validated_rows = []
    for row_group in organized_rows:
        if len(row_group) >= choices_per_item:  # Must have at least the required choices
            # Sort row by X coordinate (left to right)
            horizontally_sorted_row = sorted(row_group, key=lambda circle: circle[0])
            validated_rows.append(horizontally_sorted_row)
    
    # Create layout structure from valid rows
    layout_structure = {}
    item_counter = 1
    
    for row_group in validated_rows:
        # Process row in groups of choices_per_item
        for group_start_index in range(0, len(row_group), choices_per_item):
            item_circle_group = row_group[group_start_index:group_start_index + choices_per_item]
            if len(item_circle_group) == choices_per_item:
                layout_structure[f"Q{item_counter}"] = [(x_pos, y_pos, width_val, height_val) for x_pos, y_pos, width_val, height_val, _ in item_circle_group]
                item_counter += 1
    
    return layout_structure

def identify_selected_responses(input_image_data, layout_structure, available_choices=['A', 'B', 'C', 'D'], marking_detection_limit=0.6):
    """Detect which choice options are marked in the OMR assessment sheet"""
    grayscale_matrix, binary_threshold_image = execute_basic_preprocessing(input_image_data)
    student_selections = {}
    confidence_measurements = {}
    
    for item_identifier, circle_coordinates in layout_structure.items():
        maximum_fill_ratio = 0
        selected_choice = None
        fill_ratio_measurements = []
        
        for choice_index, (x_pos, y_pos, width_val, height_val) in enumerate(circle_coordinates):
            # Extract region of interest
            region_of_interest = binary_threshold_image[y_pos:y_pos+height_val, x_pos:x_pos+width_val]
            if region_of_interest.size > 0:
                marked_pixel_count = cv2.countNonZero(region_of_interest)
                total_pixel_count = width_val * height_val
                calculated_fill_ratio = marked_pixel_count / float(total_pixel_count)
                fill_ratio_measurements.append(calculated_fill_ratio)
                
                if calculated_fill_ratio > marking_detection_limit and calculated_fill_ratio > maximum_fill_ratio:
                    maximum_fill_ratio = calculated_fill_ratio
                    selected_choice = available_choices[choice_index] if choice_index < len(available_choices) else None
        
        student_selections[item_identifier] = selected_choice
        confidence_measurements[item_identifier] = {
            'marked_option': selected_choice,
            'fill_ratio': maximum_fill_ratio,
            'all_ratios': fill_ratio_measurements
        }
    
    return student_selections, confidence_measurements

def compute_assessment_results(student_selections, solution_reference):
    """Calculate assessment score based on student selections and solution reference"""
    if not solution_reference:
        return 0, 0, {}
    
    correct_count = 0
    total_items = len(solution_reference)
    detailed_evaluation = {}
    
    for item_identifier, correct_solution in solution_reference.items():
        student_response = student_selections.get(item_identifier)
        is_answer_correct = student_response == correct_solution
        if is_answer_correct:
            correct_count += 1
        
        detailed_evaluation[item_identifier] = {
            'correct_answer': correct_solution,
            'student_answer': student_response,
            'is_correct': is_answer_correct
        }
    
    return correct_count, total_items, detailed_evaluation

# Streamlit UI
hero_container = st.container()
with hero_container:
    header_col1, header_col2 = st.columns([3, 2])
    with header_col1:
        st.title("🔍 Advanced OMR Scanner & Analyzer")
        st.markdown("**Set A & Set B OMR Processing System**")
        st.markdown(
            """
            - Upload individual OMR sheets for instant validation
            - Run batch analysis to process entire classrooms effortlessly
            - Fine-tune OpenCV settings to match your scan quality
            """
        )
        selected_assessment_set = st.selectbox(
            "📋 Select Answer Set",
            ['A', 'B'],
            index=0 if st.session_state.active_assessment_set == 'A' else 1,
            key="main_set_selector",
            help="Choose which preloaded answer key to use for scoring."
        )
        st.session_state.active_assessment_set = selected_assessment_set
    with header_col2:
        st.metric("Preloaded Sets", len(PREDEFINED_SOLUTION_SETS))
        st.metric("Subjects per Set", len(PREDEFINED_SOLUTION_SETS['A']))
        st.metric(
            "Questions per Set",
            len(transform_solution_structure(selected_assessment_set))
        )
        st.caption("Metrics update based on the selected answer key.")

st.markdown("---")

with st.expander("👣 Quick start guide"):
    st.markdown(
        """
        1. Pick the answer key above to match your OMR template.
        2. Adjust detection thresholds and enhancements from the sidebar.
        3. Upload an OMR scan to review scores, analytics, and downloadable reports.
        """
    )

# Sidebar for configuration parameters
with st.sidebar:
    st.header("⚙️ Configuration")
    
    choices_per_item = st.selectbox("Options per question", [4, 5], index=0)
    available_choice_list = ['A', 'B', 'C', 'D'] if choices_per_item == 4 else ['A', 'B', 'C', 'D', 'E']
    
    marking_detection_limit = st.slider("Fill Detection Threshold", 0.3, 0.8, 0.6, 0.05)
    minimum_circle_size = st.slider("Min Bubble Area", 50, 500, 100, 10)
    maximum_circle_size = st.slider("Max Bubble Area", 1000, 10000, 5000, 100)
    
    st.markdown("**🔧 OpenCV Processing:**")
    apply_visual_enhancement = st.checkbox("Enable Image Enhancement", True)
    fix_orientation_errors = st.checkbox("Enable Rotation Correction", True)
    locate_document_boundaries = st.checkbox("Enable Document Detection", False)
    synchronize_with_template = st.checkbox("Enable Feature-Based Alignment", False)
    
    st.markdown("**📊 Advanced Settings:**")
    display_debug_info = st.checkbox("Show Debug Information", False)
    display_preprocessing_steps = st.checkbox("Show Preprocessing Steps", False)
    display_feature_detection = st.checkbox("Show Feature Detection", False)

# Display current solution reference info
solution_reference = transform_solution_structure(st.session_state.active_assessment_set)
st.info(f"✅ Using Set {st.session_state.active_assessment_set} answer key with {len(solution_reference)} questions")

# Main application tabs
tab1, tab2 = st.tabs(["📊 Single OMR Analysis", "📦 Batch Processing"])

with tab1:
    st.header(f"Single OMR Sheet Analysis - Set {st.session_state.active_assessment_set}")
    
    # Upload student OMR assessment sheet
    uploaded_student_file = st.file_uploader(f"Upload Set {st.session_state.active_assessment_set} OMR Sheet", 
                                   type=["jpg", "jpeg", "png"], key="student_uploader")
    
    if uploaded_student_file is not None:
        student_image_data = np.array(Image.open(uploaded_student_file))
        st.image(student_image_data, caption="Original Student OMR Sheet", use_column_width=True)
        
        with st.spinner("Analyzing OMR sheet with OpenCV..."):
            # Apply advanced OpenCV preprocessing operations
            processed_student_image, enhanced_grayscale_result, enhancement_operations, synchronization_details = execute_enhanced_preprocessing(
                student_image_data,
                apply_visual_enhancement=apply_visual_enhancement,
                fix_orientation_errors=fix_orientation_errors,
                locate_document_boundaries=locate_document_boundaries,
                synchronize_with_template=synchronize_with_template,
                template_landmarks=st.session_state.template_landmarks if synchronize_with_template else None
            )
            
            # Show preprocessing operation results
            if display_preprocessing_steps and enhancement_operations:
                st.success(f"✅ Applied corrections: {', '.join(enhancement_operations)}")
                if synchronization_details:
                    st.info(f"🎯 Alignment: {synchronization_details}")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(student_image_data, caption="Original", use_column_width=True)
                with col2:
                    if len(processed_student_image.shape) == 3:
                        st.image(cv2.cvtColor(processed_student_image, cv2.COLOR_BGR2RGB), caption="Processed", use_column_width=True)
                    else:
                        st.image(processed_student_image, caption="Processed", use_column_width=True)
            
            # Show landmark matching if enabled
            if display_feature_detection and synchronize_with_template and st.session_state.template_landmarks:
                target_keypoints, target_descriptors, target_corners, target_grayscale = extract_landmark_points(processed_student_image)
                
                if target_descriptors is not None and len(target_keypoints) > 0:
                    keypoint_visualization = cv2.drawKeypoints(processed_student_image, target_keypoints, None, 
                                                         color=(255,0,0), flags=0)
                    st.image(cv2.cvtColor(keypoint_visualization, cv2.COLOR_BGR2RGB), 
                           caption=f"Detected {len(target_keypoints)} keypoints in student sheet", use_column_width=True)
            
            # Use standard layout structure or detect circular markers
            grayscale_result, binary_threshold_result = execute_basic_preprocessing(processed_student_image)
            detected_circles = locate_circular_markers(binary_threshold_result, minimum_circle_size, maximum_circle_size)
            
            if display_debug_info:
                st.subheader("🔍 Debug Information")
                st.write(f"Total circular markers found: {len(detected_circles)}")
                
                # Show all detected circular markers before organization
                debug_visualization = student_image_data.copy()
                for circle_index, (x_pos, y_pos, width_val, height_val, area_val) in enumerate(detected_circles):
                    cv2.rectangle(debug_visualization, (x_pos, y_pos), (x_pos+width_val, y_pos+height_val), (255, 0, 0), 2)
                    cv2.putText(debug_visualization, str(circle_index), (x_pos-10, y_pos-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                
                col_debug1, col_debug2 = st.columns(2)
                with col_debug1:
                    st.image(binary_threshold_result, caption="Processed Image", use_column_width=True)
                with col_debug2:
                    st.image(cv2.cvtColor(debug_visualization, cv2.COLOR_BGR2RGB), caption="All Detected Bubbles", use_column_width=True)
            
            # Organize circular markers into layout structure
            layout_structure = structure_marker_layout(detected_circles, choices_per_item)
            
            if layout_structure:
                # Analyze with layout structure
                student_selections, confidence_measurements = identify_selected_responses(
                    processed_student_image, 
                    layout_structure, 
                    available_choice_list, 
                    marking_detection_limit
                )
                
                # Calculate assessment score using current set's solution reference
                correct_count, total_items, detailed_evaluation = compute_assessment_results(student_selections, solution_reference)
                
                # Display assessment results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Score", f"{correct_count}/{total_items}")
                with col2:
                    percentage_score = (correct_count/total_items)*100 if total_items > 0 else 0
                    st.metric("Percentage", f"{percentage_score:.1f}%")
                with col3:
                    st.metric("Grade", "A" if percentage_score >= 90 else "B" if percentage_score >= 80 else "C" if percentage_score >= 70 else "D" if percentage_score >= 60 else "F")
                
                # Detailed analysis section
                st.subheader("📋 Detailed Analysis")
                
                analysis_table_data = []
                for item_identifier, evaluation_result in detailed_evaluation.items():
                    analysis_table_data.append({
                        'Question': item_identifier,
                        'Correct Answer': evaluation_result['correct_answer'],
                        'Student Answer': evaluation_result['student_answer'] or 'Not Marked',
                        'Status': '✅ Correct' if evaluation_result['is_correct'] else '❌ Wrong',
                        'Confidence': confidence_measurements.get(item_identifier, {}).get('fill_ratio', 0)
                    })
                
                results_dataframe = pd.DataFrame(analysis_table_data)
                st.dataframe(results_dataframe, use_container_width=True)
                
                # Visualize assessment results
                visualization_image = processed_student_image.copy() if len(processed_student_image.shape) == 3 else cv2.cvtColor(processed_student_image, cv2.COLOR_GRAY2BGR)
                for item_identifier, circle_coordinates in layout_structure.items():
                    evaluation_result = detailed_evaluation.get(item_identifier, {})
                    is_answer_correct = evaluation_result.get('is_correct', False)
                    
                    for choice_index, (x_pos, y_pos, width_val, height_val) in enumerate(circle_coordinates):
                        # Color code: Green for correct, Red for wrong, Blue for not marked
                        if student_selections.get(item_identifier) == available_choice_list[choice_index]:  # This circular marker is marked
                            visualization_color = (0, 255, 0) if is_answer_correct else (0, 0, 255)  # Green if correct, Red if wrong
                        else:
                            visualization_color = (128, 128, 128)  # Gray for unmarked
                        
                        cv2.rectangle(visualization_image, (x_pos, y_pos), (x_pos+width_val, y_pos+height_val), visualization_color, 2)
                
                st.image(cv2.cvtColor(visualization_image, cv2.COLOR_BGR2RGB), caption="Analysis Results (Green=Correct, Red=Wrong)")
            else:
                st.error("❌ Could not detect circular marker pattern. Please adjust the parameters.")

with tab2:
    st.header(f"Batch OMR Processing - Set {st.session_state.active_assessment_set}")
    
    batch_uploaded_files = st.file_uploader(
        f"Upload Multiple Set {st.session_state.active_assessment_set} OMR Sheets", 
        type=["jpg", "jpeg", "png"], 
        accept_multiple_files=True,
        key="batch_uploader"
    )
    
    if batch_uploaded_files:
        st.info(f"📁 {len(batch_uploaded_files)} files uploaded for Set {st.session_state.active_assessment_set}")
        
        if st.button("🚀 Process All OMR Sheets", type="primary"):
            batch_summary_results = []
            batch_detailed_results = []
            
            batch_progress_indicator = st.progress(0)
            batch_status_display = st.empty()
            
            for file_index, uploaded_file_item in enumerate(batch_uploaded_files):
                batch_status_display.text(f"Processing {uploaded_file_item.name} with OpenCV...")
                
                # Process each file with advanced OpenCV preprocessing operations
                student_image_data = np.array(Image.open(uploaded_file_item))
                processed_student_image, enhanced_grayscale_result, enhancement_operations, synchronization_details = execute_enhanced_preprocessing(
                    student_image_data,
                    apply_visual_enhancement=apply_visual_enhancement,
                    fix_orientation_errors=fix_orientation_errors,
                    locate_document_boundaries=locate_document_boundaries,
                    synchronize_with_template=synchronize_with_template,
                    template_landmarks=st.session_state.template_landmarks if synchronize_with_template else None
                )
                
                # Detect and organize circular markers
                grayscale_result, binary_threshold_result = execute_basic_preprocessing(processed_student_image)
                detected_circles = locate_circular_markers(binary_threshold_result, minimum_circle_size, maximum_circle_size)
                layout_structure = structure_marker_layout(detected_circles, choices_per_item)
                
                if layout_structure:
                    student_selections, confidence_measurements = identify_selected_responses(
                        processed_student_image, 
                        layout_structure, 
                        available_choice_list, 
                        marking_detection_limit
                    )
                    
                    correct_count, total_items, detailed_evaluation = compute_assessment_results(student_selections, solution_reference)
                    percentage_score = (correct_count/total_items)*100 if total_items > 0 else 0
                    
                    # Summary data compilation
                    batch_summary_results.append({
                        'Student ID': uploaded_file_item.name.split('.')[0],
                        'Set': st.session_state.active_assessment_set,
                        'Score': f"{correct_count}/{total_items}",
                        'Percentage': f"{percentage_score:.1f}%",
                        'Grade': "A" if percentage_score >= 90 else "B" if percentage_score >= 80 else "C" if percentage_score >= 70 else "D" if percentage_score >= 60 else "F"
                    })
                    
                    # Detailed data for each student assessment
                    for item_identifier, evaluation_result in detailed_evaluation.items():
                        batch_detailed_results.append({
                            'Student ID': uploaded_file_item.name.split('.')[0],
                            'Set': st.session_state.active_assessment_set,
                            'Question': item_identifier,
                            'Correct Answer': evaluation_result['correct_answer'],
                            'Student Answer': evaluation_result['student_answer'] or 'Not Marked',
                            'Is Correct': evaluation_result['is_correct']
                        })
                else:
                    # If layout structure detection fails, add with zero score
                    batch_summary_results.append({
                        'Student ID': uploaded_file_item.name.split('.')[0],
                        'Set': st.session_state.active_assessment_set,
                        'Score': "0/100",
                        'Percentage': "0.0%",
                        'Grade': "F"
                    })
                
                batch_progress_indicator.progress((file_index + 1) / len(batch_uploaded_files))
            
            batch_status_display.text("✅ Processing complete!")
            
            # Display batch summary
            st.subheader("📊 Results Summary")
            summary_dataframe = pd.DataFrame(batch_summary_results)
            st.dataframe(summary_dataframe, use_container_width=True)
            
            # Statistical analysis
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                average_percentage = summary_dataframe['Percentage'].str.replace('%', '').astype(float).mean()
                st.metric("Average Score", f"{average_percentage:.1f}%")
            with col2:
                maximum_percentage = summary_dataframe['Percentage'].str.replace('%', '').astype(float).max()
                st.metric("Highest Score", f"{maximum_percentage:.1f}%")
            with col3:
                minimum_percentage = summary_dataframe['Percentage'].str.replace('%', '').astype(float).min()
                st.metric("Lowest Score", f"{minimum_percentage:.1f}%")
            with col4:
                passing_count = len(summary_dataframe[summary_dataframe['Percentage'].str.replace('%', '').astype(float) >= 60])
                st.metric("Pass Rate", f"{passing_count}/{len(summary_dataframe)}")
            
            # Download options section
            st.subheader("📥 Download Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Summary CSV download
                summary_csv_data = summary_dataframe.to_csv(index=False)
                st.download_button(
                    label="📄 Download Summary (CSV)",
                    data=summary_csv_data,
                    file_name=f"omr_results_summary_set_{st.session_state.active_assessment_set}.csv",
                    mime="text/csv"
                )
            
            with col2:
                # Detailed CSV download
                if batch_detailed_results:
                    detailed_dataframe = pd.DataFrame(batch_detailed_results)
                    detailed_csv_data = detailed_dataframe.to_csv(index=False)
                    st.download_button(
                        label="📋 Download Detailed Results (CSV)",
                        data=detailed_csv_data,
                        file_name=f"omr_results_detailed_set_{st.session_state.active_assessment_set}.csv",
                        mime="text/csv"
                    )

# Footer information section
st.markdown("---")
st.markdown("🎯 **Set A & Set B OMR Processing System:**")
st.markdown(f"- **Current Set**: {st.session_state.active_assessment_set}")
st.markdown(f"- **Questions**: {len(solution_reference)} questions per set")
st.markdown("- **Fixed Answer Keys**: Pre-loaded for both sets")
st.markdown("- **OpenCV Processing**: Advanced image enhancement and alignment")

st.markdown("💡 **Recommended Settings:**")
st.markdown("- **Good Quality Images**: Enable Enhancement + Rotation Correction")
st.markdown("- **Poor Quality/Blurry**: Enable all processing options")
st.markdown("- **Misaligned Sheets**: Enable Feature-Based Alignment")
st.markdown("- **Perspective Issues**: Enable Document Detection")
st.markdown("- **Debug Issues**: Enable Debug + Preprocessing Steps + Feature Detection")

st.markdown("⚠️ **Important Notes:**")
st.markdown("- Switch between Set A and Set B using the sidebar")
st.markdown("- Answer keys are fixed and pre-loaded for both sets")
st.markdown("- Feature detection may take longer but provides better accuracy")
st.markdown("- Use debug options to troubleshoot detection problems")