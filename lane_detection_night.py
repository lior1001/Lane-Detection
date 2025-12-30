"""
Lane Detection System - FINAL PERFECT LENGTH
Computer Vision Project 1 - Reichman University

Adjustments:
- ROI_TOP_Y set to 0.70: The "Goldilocks" length (not too long, not too short).
- All start-up fixes and stability logic preserved.
"""

import cv2
import numpy as np
import os
import sys
from typing import Tuple, List, Optional
from collections import deque

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Color Filtering
WHITE_LOWER = np.array([0, 165, 0]) 
WHITE_UPPER = np.array([180, 255, 255])

YELLOW_LOWER = np.array([15, 40, 80])
YELLOW_UPPER = np.array([35, 255, 255])

# Canny Edge Detection
CANNY_LOW_THRESHOLD = 40
CANNY_HIGH_THRESHOLD = 150
GAUSSIAN_KERNEL_SIZE = 5

# Hough Transform
HOUGH_RHO = 2
HOUGH_THETA_DEG = 1
HOUGH_THRESHOLD = 55
HOUGH_MIN_LINE_LENGTH = 20  
HOUGH_MAX_LINE_GAP = 100

# Line Filtering
MIN_SLOPE_LEFT = -0.6
MIN_SLOPE_RIGHT = 0.7

# ROI (REGION OF INTEREST)
ROI_BOTTOM_LEFT_X = 0.05
ROI_BOTTOM_RIGHT_X = 1.00 
ROI_TOP_LEFT_X = 0.45
ROI_TOP_RIGHT_X = 0.65

# התיקון הסופי: 0.70 (אמצע הדרך)
ROI_TOP_Y = 0.68

# Smoothing Configuration
SMOOTH_WINDOW_SIZE = 15 
MOVEMENT_RESPONSIVENESS = 0.25 

# Lane Change Detection Config
LANE_CHANGE_THRESHOLD = 45
LANE_CHANGE_CONSECUTIVE_FRAMES = 5

# Visualization
LANE_LINE_COLOR = (0, 0, 255)
LANE_LINE_THICKNESS = 10
LANE_POLYGON_COLOR = (0, 255, 0)
LANE_POLYGON_ALPHA = 0.30


# ============================================================================
# LANE DETECTOR CLASS
# ============================================================================

class ImprovedLaneDetector:
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.roi_vertices = self._calculate_roi()
        
        # History buffers
        self.left_line_history = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.right_line_history = deque(maxlen=SMOOTH_WINDOW_SIZE)
        
        # משתנים לשמירת המיקום האחרון המצויר
        self.last_drawn_left = None
        self.last_drawn_right = None
        
        self.prev_left_line = None
        self.prev_right_line = None
        
        # מונה לזיהוי רצף של פריימים בסטייה
        self.lane_change_counter = 0
        self.lane_change_direction = ""
        
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        self.stats = {
            'total_frames': 0,
            'successful_detections': 0,
            'lane_changes': 0,
            'lane_change_frames': []
        }
    
    def _calculate_roi(self) -> np.ndarray:
        height, width = self.height, self.width
        
        bottom_left = [int(width * ROI_BOTTOM_LEFT_X), height]
        bottom_right = [int(width * ROI_BOTTOM_RIGHT_X), height]
        top_left = [int(width * ROI_TOP_LEFT_X), int(height * ROI_TOP_Y)]
        top_right = [int(width * ROI_TOP_RIGHT_X), int(height * ROI_TOP_Y)]
        
        vertices = np.array([[bottom_left, top_left, top_right, bottom_right]], dtype=np.int32)
        return vertices
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enhanced = self.clahe.apply(l)
        enhanced_lab = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return enhanced
    
    def apply_roi(self, image: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, self.roi_vertices, 255)
        return cv2.bitwise_and(image, mask)
    
    def color_filter(self, image: np.ndarray) -> np.ndarray:
        enhanced = self.enhance_contrast(image)
        hls = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HLS)
        white_mask = cv2.inRange(hls, WHITE_LOWER, WHITE_UPPER)
        yellow_mask = cv2.inRange(hls, YELLOW_LOWER, YELLOW_UPPER)
        combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
        kernel = np.ones((3, 3), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        return combined_mask
    
    def canny_edge_detection(self, image: np.ndarray) -> np.ndarray:
        blurred = cv2.bilateralFilter(image, 15, 120, 120)
        blurred = cv2.GaussianBlur(blurred, (GAUSSIAN_KERNEL_SIZE, GAUSSIAN_KERNEL_SIZE), 0)
        edges = cv2.Canny(blurred, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)
        return edges
    
    def hough_transform(self, edges: np.ndarray) -> Optional[np.ndarray]:
        lines = cv2.HoughLinesP(
            edges,
            rho=HOUGH_RHO,
            theta=np.pi/180 * HOUGH_THETA_DEG,
            threshold=HOUGH_THRESHOLD,
            minLineLength=HOUGH_MIN_LINE_LENGTH,
            maxLineGap=HOUGH_MAX_LINE_GAP
        )
        return lines
    
    def separate_lines(self, lines: np.ndarray) -> Tuple[List, List]:
        left_lines = []
        right_lines = []
        
        if lines is None:
            return left_lines, right_lines
        
        height, width = self.height, self.width
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0: continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            if slope < MIN_SLOPE_LEFT and x1 < width * 0.50:
                left_lines.append(line[0])
            elif slope > MIN_SLOPE_RIGHT and x1 > width * 0.50:
                right_lines.append(line[0])
        
        return left_lines, right_lines
    
    def average_lines(self, lines: List) -> Optional[Tuple[int, int, int, int]]:
        if not lines:
            return None
        
        height = self.height
        
        # מיון: קווים תחתונים (קרובים) ראשונים
        lines = sorted(lines, key=lambda line: max(line[1], line[3]), reverse=True)
        
        # לקיחת ה-60% הקרובים
        num_lines = len(lines)
        if num_lines > 2:
            num_to_keep = max(2, int(num_lines * 0.6))
            lines = lines[:num_to_keep]
        
        if len(lines) > 2:
            slopes = []
            for line in lines:
                x1, y1, x2, y2 = line
                if x2 - x1 != 0:
                    slopes.append((y2 - y1) / (x2 - x1))
            
            if slopes:
                median_slope = np.median(slopes)
                filtered_lines = []
                for line in lines:
                    x1, y1, x2, y2 = line
                    if x2 - x1 != 0:
                        slope = (y2 - y1) / (x2 - x1)
                        if abs(slope - median_slope) < 0.06: 
                            filtered_lines.append(line)
                if filtered_lines:
                    lines = filtered_lines
        
        x_coords = []
        y_coords = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if len(x_coords) < 2:
            return None
        
        try:
            poly = np.polyfit(y_coords, x_coords, 1)
            slope = poly[0]
            intercept = poly[1]
            
            y1 = height
            y2 = int(height * ROI_TOP_Y)
            x1 = int(slope * y1 + intercept)
            x2 = int(slope * y2 + intercept)
            
            return (x1, y1, x2, y2)
        except:
            return None
    
    def weighted_smooth(self, current: Optional[Tuple], history: deque, last_drawn: Optional[Tuple]) -> Optional[Tuple]:
        if current is not None:
            history.append(current)
        
        if len(history) == 0:
            return last_drawn if last_drawn is not None else None
            
        avg_x1 = np.mean([line[0] for line in history])
        avg_y1 = np.mean([line[1] for line in history])
        avg_x2 = np.mean([line[2] for line in history])
        avg_y2 = np.mean([line[3] for line in history])
        
        target_line = (avg_x1, avg_y1, avg_x2, avg_y2)
        
        if last_drawn is None:
            return tuple(map(int, target_line))
            
        alpha = MOVEMENT_RESPONSIVENESS
        
        new_x1 = last_drawn[0] * (1 - alpha) + target_line[0] * alpha
        new_y1 = last_drawn[1] * (1 - alpha) + target_line[1] * alpha
        new_x2 = last_drawn[2] * (1 - alpha) + target_line[2] * alpha
        new_y2 = last_drawn[3] * (1 - alpha) + target_line[3] * alpha
        
        return (int(new_x1), int(new_y1), int(new_x2), int(new_y2))
    
    def detect_lane_change(self, left: Optional[Tuple], right: Optional[Tuple]) -> bool:
        if (left is None or right is None):
            if self.lane_change_counter > 0:
                self.lane_change_counter += 1
                if self.lane_change_counter >= LANE_CHANGE_CONSECUTIVE_FRAMES:
                    return True
            return False

        lane_center = (left[0] + right[0]) / 2
        screen_center = self.width / 2
        deviation = lane_center - screen_center
        
        if abs(deviation) > LANE_CHANGE_THRESHOLD:
            self.lane_change_counter += 1
            self.lane_change_direction = "LEFT <<<" if deviation > 0 else ">>> RIGHT"
        else:
            self.lane_change_counter = 0
            
        if self.lane_change_counter >= LANE_CHANGE_CONSECUTIVE_FRAMES:
            return True
            
        return False
    
    def draw_lanes(self, image: np.ndarray, left: Optional[Tuple], right: Optional[Tuple]) -> np.ndarray:
        overlay = image.copy()
        
        if left is not None:
            cv2.line(image, (left[0], left[1]), (left[2], left[3]), LANE_LINE_COLOR, LANE_LINE_THICKNESS)
        
        if right is not None:
            cv2.line(image, (right[0], right[1]), (right[2], right[3]), LANE_LINE_COLOR, LANE_LINE_THICKNESS)
        
        if left is not None and right is not None:
            polygon = np.array([
                [left[0], left[1]],
                [left[2], left[3]],
                [right[2], right[3]],
                [right[0], right[1]]
            ], dtype=np.int32)
            cv2.fillPoly(overlay, [polygon], LANE_POLYGON_COLOR)
            cv2.addWeighted(overlay, LANE_POLYGON_ALPHA, image, 1 - LANE_POLYGON_ALPHA, 0, image)
        
        return image
    
    def add_info_text(self, image: np.ndarray, frame_num: int, lane_change: bool) -> np.ndarray:
        cv2.putText(image, f"Frame: {frame_num}/{self.total_frames}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if lane_change:
            message = f"LANE CHANGE {self.lane_change_direction}"
            cv2.putText(image, message, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return image
    
    def process_frame(self, frame: np.ndarray, frame_num: int) -> np.ndarray:
        color_filtered = self.color_filter(frame)
        roi_filtered = self.apply_roi(color_filtered)
        edges = self.canny_edge_detection(roi_filtered)
        lines = self.hough_transform(edges)
        left_lines, right_lines = self.separate_lines(lines)
        
        left_line_raw = self.average_lines(left_lines)
        right_line_raw = self.average_lines(right_lines)
        
        left_line = self.weighted_smooth(left_line_raw, self.left_line_history, self.last_drawn_left)
        right_line = self.weighted_smooth(right_line_raw, self.right_line_history, self.last_drawn_right)
        
        self.last_drawn_left = left_line
        self.last_drawn_right = right_line
        
        lane_change = self.detect_lane_change(left_line, right_line)
        if lane_change:
            if self.lane_change_counter == LANE_CHANGE_CONSECUTIVE_FRAMES:
                self.stats['lane_changes'] += 1
                self.stats['lane_change_frames'].append(frame_num)
        
        result = self.draw_lanes(frame.copy(), left_line, right_line)
        result = self.add_info_text(result, frame_num, lane_change)
        
        self.prev_left_line = left_line
        self.prev_right_line = right_line
        
        self.stats['total_frames'] += 1
        if left_line is not None and right_line is not None:
            self.stats['successful_detections'] += 1
        
        return result
    
    def process_video(self, output_path: str = "output_final.mp4"):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))

        print(f"Processing video: {self.video_path}...")
        frame_num = 0
        
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret: break
            processed = self.process_frame(frame, frame_num)
            out.write(processed)
            if frame_num % 30 == 0: print(f"Frame {frame_num}/{self.total_frames}")
            frame_num += 1
            
        self.cap.release()
        out.release()

        print("-" * 70)
        print("\n PROCESSING COMPLETE!\n")
        print("=" * 70)
        print("RESULTS SUMMARY:")
        print("=" * 70)
        print(f"\n Output Video: {output_path}")
        print(f"\n Statistics:")
        print(f"   Total frames:          {self.stats['total_frames']}")
        print(f"   Successful detections: {self.stats['successful_detections']}")
        
        if self.stats['total_frames'] > 0:
            rate = (self.stats['successful_detections'] / self.stats['total_frames']) * 100
            print(f"   Detection rate:        {rate:.1f}% ")
        
        print(f"   Lane changes detected: {self.stats['lane_changes']}")

        if self.stats['lane_change_frames']:
            frames = self.stats['lane_change_frames']
            print(f"   Change at frames:      {frames}")
        
        print("\n" + "=" * 70 + "\n")

        return self.stats

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 lane_detection.py <input_video.mp4>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print("Error: Video file not found")
        sys.exit(1)
    
    detector = ImprovedLaneDetector(video_path)
    detector.process_video()
    print("Done!")

if __name__ == "__main__":
    main()