# 🚗 Advanced Lane Detection & Tracking System

A robust, real-time lane detection system built with Python and OpenCV. This project implements a custom computer vision pipeline to detect lane lines, smooth their movement, and accurately predict lane changes on both winding roads and straight highways, during the day or during the night.

---

### 🎥 [View Live Demo / Output Videos](https://drive.google.com/drive/folders/1YNr_dykctt-k8ZVGGKhsPex5qiZOIo6E?usp=sharing)

---

## 📖 Overview
This system processes raw dashcam footage to identify lane boundaries and monitor vehicle position. This algorithm is tuned to handle **real-world challenges** such as:
* **Dynamic Shadows:** Filtering out shadows cast by trees and adjacent vehicles.
* **Worn Lane Markings:** Detecting faint or broken lines on older roads.
* **Drifting:** Distinguishing between natural driving drift and intentional lane changes.

## 🛠️ The Algorithm Pipeline

The system follows a multi-stage processing pipeline for every video frame:

### 1. Preprocessing & Enhancement
* **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhances the contrast of the grayscale image to bring out worn-out lane markings.
* **Dual-Mode Edge Detection:** Combines **Color Filtering** (White/Yellow masks in HLS space) with **Structure Analysis** (Canny edges on high-contrast grayscale) to detect both colored paint and black tar seams.

### 2. Feature Extraction
* **Region of Interest (ROI):** A dynamic mask focuses only on the road ahead, cropping out the sky and peripheral distractions.
* **Hough Transform:** Uses the Probabilistic Hough Transform to convert edge pixels into vector line segments.

### 3. Advanced Filtering & Logic
* **Slope Filtering:** Eliminates horizontal noise (cracks, shadows) by enforcing strict slope thresholds.
* **Proximity Sorting:** Prioritizes line segments closest to the vehicle's hood, which are statistically more reliable than distant lines.
* **Linear Regression:** Fits a stable linear model ($x = my + b$) to the filtered points to generate a single, continuous line for each side.

### 4. Stabilization & Event Detection
* **Temporal Smoothing:** Uses a **Weighted Moving Average** (Deque buffer of 8 frames) to prevent "jitter" and ensure smooth line animations.
* **Lane Change Detection:** Calculates the deviation of the lane center relative to the screen center. It triggers an alert only if the deviation exceeds a threshold for a certain number of **consecutive frames**.
* **Sanity Checks:** A "Width Filter" rejects false detections where the lane appears impossibly narrow (shadow artifacts) or impossibly wide.


---
*Created by [Your Name] - 3rd Year Computer Science Student, Reichman University.*
