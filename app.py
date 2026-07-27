import streamlit as st
import cv2
import mediapipe as mp
import tempfile
import numpy as np
import plotly.graph_objects as go
import os
import warnings
from plotly.subplots import make_subplots
from datetime import datetime
import json

# Set environment variables to limit threading
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# --- MediaPipe Initialization ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# --- Simple K-Means implementation ---
def simple_kmeans(data, n_clusters=4, max_iters=100, random_state=42):
    np.random.seed(random_state)
    data = np.array(data)
    n_samples = len(data)

    indices = np.random.choice(n_samples, n_clusters, replace=False)
    centroids = data[indices].copy()
    labels = np.zeros(n_samples, dtype=int)

    for iteration in range(max_iters):
        old_labels = labels.copy()
        for i in range(n_samples):
            distances = [np.linalg.norm(data[i] - centroid) for centroid in centroids]
            labels[i] = np.argmin(distances)

        for k in range(n_clusters):
            cluster_points = data[labels == k]
            if len(cluster_points) > 0:
                centroids[k] = cluster_points.mean(axis=0)

        if np.array_equal(labels, old_labels):
            break

    return labels


# --- Ideal Ergonomic Posture Generation ---
def generate_ideal_sitting_posture(reference_landmarks, frame_width, frame_height):
    ideal_landmarks = []

    ref_hip_center_x = (reference_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x +
                        reference_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x) / 2
    ref_hip_center_y = (reference_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y +
                        reference_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2

    ref_shoulder_y = (reference_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y +
                      reference_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y) / 2
    torso_length = abs(ref_hip_center_y - ref_shoulder_y)

    hip_center = {'x': ref_hip_center_x, 'y': ref_hip_center_y, 'z': 0}

    # Spine and head (vertical alignment)
    spine_mid = {'x': hip_center['x'], 'y': hip_center['y'] - torso_length * 0.3, 'z': 0}
    shoulder_center = {'x': hip_center['x'], 'y': hip_center['y'] - torso_length, 'z': 0}
    neck = {'x': hip_center['x'], 'y': shoulder_center['y'] - torso_length * 0.15, 'z': 0}
    head = {'x': hip_center['x'], 'y': neck['y'] - torso_length * 0.25, 'z': 0}

    shoulder_width = torso_length * 0.5
    left_shoulder = {'x': shoulder_center['x'] - shoulder_width / 2, 'y': shoulder_center['y'], 'z': 0}
    right_shoulder = {'x': shoulder_center['x'] + shoulder_width / 2, 'y': shoulder_center['y'], 'z': 0}

    upper_arm_length = torso_length * 0.4
    forearm_length = torso_length * 0.35

    left_elbow = {'x': left_shoulder['x'], 'y': left_shoulder['y'] + upper_arm_length, 'z': 0}
    right_elbow = {'x': right_shoulder['x'], 'y': right_shoulder['y'] + upper_arm_length, 'z': 0}

    left_wrist = {'x': left_elbow['x'] + forearm_length * 0.3, 'y': left_elbow['y'] + forearm_length * 0.9, 'z': 0}
    right_wrist = {'x': right_elbow['x'] - forearm_length * 0.3, 'y': right_elbow['y'] + forearm_length * 0.9, 'z': 0}

    hip_width = torso_length * 0.4
    left_hip = {'x': hip_center['x'] - hip_width / 2, 'y': hip_center['y'], 'z': 0}
    right_hip = {'x': hip_center['x'] + hip_width / 2, 'y': hip_center['y'], 'z': 0}

    thigh_length = torso_length * 0.5
    left_knee = {'x': left_hip['x'] - thigh_length * 0.1, 'y': left_hip['y'] + thigh_length * 0.95, 'z': 0}
    right_knee = {'x': right_hip['x'] + thigh_length * 0.1, 'y': right_hip['y'] + thigh_length * 0.95, 'z': 0}

    lower_leg_length = torso_length * 0.55
    left_ankle = {'x': left_knee['x'], 'y': left_knee['y'] + lower_leg_length, 'z': 0}
    right_ankle = {'x': right_knee['x'], 'y': right_knee['y'] + lower_leg_length, 'z': 0}

    foot_length = torso_length * 0.25
    left_foot = {'x': left_ankle['x'] + foot_length * 0.5, 'y': left_ankle['y'], 'z': 0}
    right_foot = {'x': right_ankle['x'] + foot_length * 0.5, 'y': right_ankle['y'], 'z': 0}

    landmark_positions = {
        mp_pose.PoseLandmark.NOSE.value: head,
        mp_pose.PoseLandmark.LEFT_EYE.value: {'x': head['x'] - torso_length * 0.05, 'y': head['y'], 'z': 0},
        mp_pose.PoseLandmark.RIGHT_EYE.value: {'x': head['x'] + torso_length * 0.05, 'y': head['y'], 'z': 0},
        mp_pose.PoseLandmark.LEFT_EAR.value: {'x': head['x'] - torso_length * 0.08, 'y': head['y'] + torso_length * 0.05, 'z': 0},
        mp_pose.PoseLandmark.RIGHT_EAR.value: {'x': head['x'] + torso_length * 0.08, 'y': head['y'] + torso_length * 0.05, 'z': 0},
        mp_pose.PoseLandmark.MOUTH_LEFT.value: {'x': head['x'] - torso_length * 0.03, 'y': head['y'] + torso_length * 0.08, 'z': 0},
        mp_pose.PoseLandmark.MOUTH_RIGHT.value: {'x': head['x'] + torso_length * 0.03, 'y': head['y'] + torso_length * 0.08, 'z': 0},
        mp_pose.PoseLandmark.LEFT_SHOULDER.value: left_shoulder,
        mp_pose.PoseLandmark.RIGHT_SHOULDER.value: right_shoulder,
        mp_pose.PoseLandmark.LEFT_ELBOW.value: left_elbow,
        mp_pose.PoseLandmark.RIGHT_ELBOW.value: right_elbow,
        mp_pose.PoseLandmark.LEFT_WRIST.value: left_wrist,
        mp_pose.PoseLandmark.RIGHT_WRIST.value: right_wrist,
        mp_pose.PoseLandmark.LEFT_PINKY.value: {'x': left_wrist['x'] - torso_length * 0.05, 'y': left_wrist['y'] + torso_length * 0.08, 'z': 0},
        mp_pose.PoseLandmark.RIGHT_PINKY.value: {'x': right_wrist['x'] + torso_length * 0.05, 'y': right_wrist['y'] + torso_length * 0.08, 'z': 0},
        mp_pose.PoseLandmark.LEFT_INDEX.value: {'x': left_wrist['x'], 'y': left_wrist['y'] + torso_length * 0.1, 'z': 0},
        mp_pose.PoseLandmark.RIGHT_INDEX.value: {'x': right_wrist['x'], 'y': right_wrist['y'] + torso_length * 0.1, 'z': 0},
        mp_pose.PoseLandmark.LEFT_THUMB.value: {'x': left_wrist['x'] + torso_length * 0.03, 'y': left_wrist['y'] + torso_length * 0.05, 'z': 0},
        mp_pose.PoseLandmark.RIGHT_THUMB.value: {'x': right_wrist['x'] - torso_length * 0.03, 'y': right_wrist['y'] + torso_length * 0.05, 'z': 0},
        mp_pose.PoseLandmark.LEFT_HIP.value: left_hip,
        mp_pose.PoseLandmark.RIGHT_HIP.value: right_hip,
        mp_pose.PoseLandmark.LEFT_KNEE.value: left_knee,
        mp_pose.PoseLandmark.RIGHT_KNEE.value: right_knee,
        mp_pose.PoseLandmark.LEFT_ANKLE.value: left_ankle,
        mp_pose.PoseLandmark.RIGHT_ANKLE.value: right_ankle,
        mp_pose.PoseLandmark.LEFT_HEEL.value: left_ankle,
        mp_pose.PoseLandmark.RIGHT_HEEL.value: right_ankle,
        mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value: left_foot,
        mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value: right_foot,
    }

    for i in range(33):
        if i in landmark_positions:
            ideal_landmarks.append(landmark_positions[i])
        else:
            ideal_landmarks.append(hip_center)

    return ideal_landmarks


def create_side_by_side_comparison(actual_landmarks, ideal_landmarks, frame_width, frame_height):
    """Creates a cleaner side-by-side comparison with labeled views"""

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Your Current Posture", "Ideal Ergonomic Posture"),
        horizontal_spacing=0.05
    )

    # --- Your Posture (Left) ---
    actual_connections_x, actual_connections_y = [], []
    for connection in mp_pose.POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if actual_landmarks[start_idx].visibility > 0.5 and actual_landmarks[end_idx].visibility > 0.5:
            actual_connections_x.extend([
                actual_landmarks[start_idx].x * frame_width,
                actual_landmarks[end_idx].x * frame_width,
                None
            ])
            actual_connections_y.extend([
                actual_landmarks[start_idx].y * frame_height,
                actual_landmarks[end_idx].y * frame_height,
                None
            ])

    fig.add_trace(go.Scatter(
        x=actual_connections_x, y=actual_connections_y,
        mode='lines',
        line=dict(color='#FF6B6B', width=3),
        name='Your Posture',
        showlegend=False
    ), row=1, col=1)

    actual_joints_x = [lm.x * frame_width for lm in actual_landmarks]
    actual_joints_y = [lm.y * frame_height for lm in actual_landmarks]
    fig.add_trace(go.Scatter(
        x=actual_joints_x, y=actual_joints_y,
        mode='markers',
        marker=dict(color='#FF6B6B', size=6, line=dict(color='white', width=1)),
        name='Your Joints',
        showlegend=False
    ), row=1, col=1)

    # --- Ideal Posture (Right) ---
    ideal_connections_x, ideal_connections_y = [], []
    for connection in mp_pose.POSE_CONNECTIONS:
        start_idx, end_idx = connection
        ideal_connections_x.extend([
            ideal_landmarks[start_idx]['x'] * frame_width,
            ideal_landmarks[end_idx]['x'] * frame_width,
            None
        ])
        ideal_connections_y.extend([
            ideal_landmarks[start_idx]['y'] * frame_height,
            ideal_landmarks[end_idx]['y'] * frame_height,
            None
        ])

    fig.add_trace(go.Scatter(
        x=ideal_connections_x, y=ideal_connections_y,
        mode='lines',
        line=dict(color='#4ECDC4', width=3),
        name='Ideal Posture',
        showlegend=False
    ), row=1, col=2)

    ideal_joints_x = [lm['x'] * frame_width for lm in ideal_landmarks]
    ideal_joints_y = [lm['y'] * frame_height for lm in ideal_landmarks]
    fig.add_trace(go.Scatter(
        x=ideal_joints_x, y=ideal_joints_y,
        mode='markers',
        marker=dict(color='#4ECDC4', size=6, line=dict(color='white', width=1)),
        name='Ideal Joints',
        showlegend=False
    ), row=1, col=2)

    # Configure Layout
    fig.update_xaxes(visible=False, range=[0, frame_width])
    fig.update_yaxes(visible=False, range=[frame_height, 0], scaleanchor="x", scaleratio=1)

    fig.update_layout(
        plot_bgcolor='#1a1a1a',
        paper_bgcolor='#0d0d0d',
        font=dict(color='white', size=14),
        height=600,
        margin=dict(l=20, r=20, b=20, t=50),
        annotations=[
            dict(text="Your Current Posture", x=0.225, y=1.05, xref="paper", yref="paper",
                 showarrow=False, font=dict(size=16, color='#FF6B6B')),
            dict(text="Ideal Ergonomic Posture", x=0.775, y=1.05, xref="paper", yref="paper",
                 showarrow=False, font=dict(size=16, color='#4ECDC4'))
        ]
    )

    return fig


def calculate_real_world_dimensions(landmarks, frame_width, frame_height, assumed_height_cm=170):
    """
    Calculate real-world ergonomic dimensions in centimeters.
    Uses assumed height to scale everything.
    """
    def pixel_distance(p1, p2):
        return np.sqrt((p1.x * frame_width - p2.x * frame_width) ** 2 +
                       (p1.y * frame_height - p2.y * frame_height) ** 2)

    # Calculate actual body height in pixels
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    body_height_pixels = pixel_distance(nose, ankle)

    # Scale factor: cm per pixel
    scale = assumed_height_cm / body_height_pixels

    # Calculate key measurements
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]

    measurements = {
        'torso_length': pixel_distance(left_shoulder, left_hip) * scale,
        'thigh_length': pixel_distance(left_hip, left_knee) * scale,
        'shin_length': pixel_distance(left_knee, left_ankle) * scale,
        'upper_arm': pixel_distance(left_shoulder, left_elbow) * scale,
        'shoulder_width': pixel_distance(left_shoulder, right_shoulder) * scale,
        'seat_height': pixel_distance(left_hip, left_ankle) * scale,
    }

    return measurements


def calculate_chair_dimensions(real_measurements):
    """
    Calculate ideal ergonomic chair dimensions based on body measurements.
    Returns a dictionary with all chair specifications.
    """
    chair_specs = {
        # Seat specifications
        "seat_height_min": real_measurements['shin_length'] - 2,
        "seat_height_max": real_measurements['shin_length'] + 2,
        "seat_height_ideal": real_measurements['shin_length'],

        "seat_depth_min": real_measurements['thigh_length'] * 0.70,
        "seat_depth_max": real_measurements['thigh_length'] * 0.80,
        "seat_depth_ideal": real_measurements['thigh_length'] * 0.75,

        "seat_width_min": real_measurements['shoulder_width'] * 1.1,
        "seat_width_ideal": real_measurements['shoulder_width'] * 1.2,

        # Backrest specifications
        "backrest_height_min": real_measurements['torso_length'] * 1.2,
        "backrest_height_max": real_measurements['torso_length'] * 1.5,
        "backrest_height_ideal": real_measurements['torso_length'] * 1.35,

        "backrest_width_min": real_measurements['shoulder_width'] * 0.9,
        "backrest_width_ideal": real_measurements['shoulder_width'] * 1.0,

        "lumbar_support_height": real_measurements['torso_length'] * 0.4,
        "lumbar_support_depth": 3.0,

        # Armrest specifications
        "armrest_height_from_seat": real_measurements['torso_length'] * 0.3,
        "armrest_height_from_floor": real_measurements['shin_length'] + (real_measurements['torso_length'] * 0.3),
        "armrest_width_apart": real_measurements['shoulder_width'] * 0.95,
        "armrest_length": real_measurements['upper_arm'] * 0.6,

        # Additional specs
        "base_diameter": real_measurements['shoulder_width'] * 1.3,
        "recline_angle_min": 90,
        "recline_angle_max": 120,
    }

    return chair_specs


def calculate_posture_metrics(actual_landmarks, ideal_landmarks):
    metrics = {}

    def calculate_angle(p1, p2, p3):
        v1 = np.array([p1['x'] - p2['x'], p1['y'] - p2['y']])
        v2 = np.array([p3['x'] - p2['x'], p3['y'] - p2['y']])
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return np.degrees(angle)

    def lm_to_dict(lm):
        return {'x': lm.x, 'y': lm.y, 'z': lm.z}

    actual_shoulder = lm_to_dict(actual_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value])
    actual_hip = lm_to_dict(actual_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value])
    actual_knee = lm_to_dict(actual_landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value])
    actual_ankle = lm_to_dict(actual_landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value])
    actual_nose = lm_to_dict(actual_landmarks[mp_pose.PoseLandmark.NOSE.value])

    back_angle = calculate_angle(actual_shoulder, actual_hip, actual_knee)
    metrics['back_angle'] = back_angle
    metrics['back_deviation'] = abs(back_angle - 90)

    knee_angle = calculate_angle(actual_hip, actual_knee, actual_ankle)
    metrics['knee_angle'] = knee_angle
    metrics['knee_deviation'] = abs(knee_angle - 90)

    neck_forward_lean = abs(actual_nose['x'] - actual_shoulder['x']) * 100
    metrics['neck_forward_lean'] = neck_forward_lean

    return metrics


# --- Analysis Functions ---
def analyze_single_frame(video_path, frame_number):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    cap.release()
    if not success:
        return None, None

    frame_height, frame_width, _ = frame.shape

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        if not results.pose_landmarks:
            return None, None

        landmarks = results.pose_landmarks.landmark

        fig = go.Figure()

        connections_x, connections_y = [], []
        for connection in mp_pose.POSE_CONNECTIONS:
            start_idx, end_idx = connection
            if landmarks[start_idx].visibility > 0.5 and landmarks[end_idx].visibility > 0.5:
                connections_x.extend([landmarks[start_idx].x * frame_width, landmarks[end_idx].x * frame_width, None])
                connections_y.extend([landmarks[start_idx].y * frame_height, landmarks[end_idx].y * frame_height, None])
        fig.add_trace(go.Scatter(x=connections_x, y=connections_y, mode='lines',
                                 line=dict(color='#4ECDC4', width=3), showlegend=False))

        joints_x = [lm.x * frame_width for lm in landmarks]
        joints_y = [lm.y * frame_height for lm in landmarks]
        fig.add_trace(go.Scatter(
            x=joints_x, y=joints_y, mode='markers',
            marker=dict(color='#FF6B6B', size=8, line=dict(color='white', width=2)),
            showlegend=False
        ))

        fig.update_layout(
            showlegend=False,
            plot_bgcolor='#1a1a1a',
            paper_bgcolor='#0d0d0d',
            xaxis=dict(visible=False, range=[0, frame_width]),
            yaxis=dict(visible=False, range=[frame_height, 0], scaleanchor="x", scaleratio=1),
            width=700, height=700,
            margin=dict(l=0, r=0, b=0, t=0)
        )

        return fig, (landmarks, frame_width, frame_height)


def find_best_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return -1

    all_poses, frame_indices, stability_scores, prev_landmarks = [], [], [], None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress_bar = st.progress(0)

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        frame_num = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            progress_bar.progress(min(frame_num / total_frames, 1.0))

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                pose_data = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks]).flatten()
                all_poses.append(pose_data)
                frame_indices.append(frame_num)

                if prev_landmarks:
                    motion = sum(np.linalg.norm(np.array([lm.x, lm.y, lm.z]) - np.array([plm.x, plm.y, plm.z]))
                                 for lm, plm in zip(landmarks, prev_landmarks))
                    stability_scores.append(motion)
                else:
                    stability_scores.append(float('inf'))
                prev_landmarks = landmarks
            frame_num += 1

    cap.release()
    progress_bar.empty()

    if not all_poses:
        return -1

    num_clusters = min(4, len(all_poses))
    if num_clusters <= 1:
        return frame_indices[0] if frame_indices else -1

    labels = simple_kmeans(all_poses, n_clusters=num_clusters, random_state=42)
    largest_cluster_label = np.argmax(np.bincount(labels))
    dominant_pose_indices = [i for i, label in enumerate(labels) if label == largest_cluster_label]

    best_candidate_frame_index, best_candidate_score = -1, -1

    for idx in dominant_pose_indices:
        original_frame_idx = frame_indices[idx]
        pose_data_full = all_poses[idx].reshape((33, 4))
        stability = stability_scores[idx]

        left_shoulder_x = pose_data_full[mp_pose.PoseLandmark.LEFT_SHOULDER.value][0]
        right_shoulder_x = pose_data_full[mp_pose.PoseLandmark.RIGHT_SHOULDER.value][0]
        profile_score = abs(left_shoulder_x - right_shoulder_x)

        combined_score = stability * (profile_score + 0.1)

        if best_candidate_frame_index == -1 or combined_score < best_candidate_score:
            best_candidate_score = combined_score
            best_candidate_frame_index = original_frame_idx

    return best_candidate_frame_index


# NOTE: This file is the core analysis engine for SEAT. The full Streamlit UI
# (report tabs, downloadable chair-spec text/JSON, recommendations) is documented
# in the README. See README.md for the feature list and run instructions.

def main():
    st.set_page_config(layout="wide", page_title="SEAT — Ergonomic Posture Analyzer")
    st.markdown('<h1>SEAT — Smart Ergonomic Assessment Tool</h1>', unsafe_allow_html=True)
    st.write(
        "Upload a short side-view video of yourself seated. SEAT detects your posture "
        "with MediaPipe Pose, compares it against an ideal ergonomic reference, and "
        "computes personalized chair dimensions (seat, backrest, armrests) as a report."
    )

    uploaded_file = st.file_uploader("Upload your video file", type=["mp4", "mov", "avi"])
    if uploaded_file is None:
        st.info("Awaiting a video upload to begin analysis.")
        return

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    input_video_path = tfile.name

    cap = cv2.VideoCapture(input_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    st.header("Step 1: Your Video")
    st.video(input_video_path)

    st.header("Step 2: Frame Selection")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Auto-find best frame", use_container_width=True):
            with st.spinner("Analyzing video..."):
                best = find_best_frame(input_video_path)
                if best != -1:
                    st.session_state["best_frame"] = best
                    st.success(f"Best frame: #{best}")
                else:
                    st.error("Could not detect a pose in the video.")
    with col2:
        selected_frame = st.slider("Or select a frame manually", 0, max(total_frames - 1, 0),
                                   st.session_state.get("best_frame", 0))

    st.header("Step 3: Ergonomic Analysis")
    height_input = st.number_input("Your height (cm)", min_value=140, max_value=220, value=170, step=1)

    if st.button("Generate report", use_container_width=True, type="primary"):
        fig, landmark_data = analyze_single_frame(input_video_path, selected_frame)
        if not fig:
            st.error("No pose detected in this frame. Try another frame.")
            return
        st.plotly_chart(fig, use_container_width=True)

        landmarks, frame_width, frame_height = landmark_data
        ideal_landmarks = generate_ideal_sitting_posture(landmarks, frame_width, frame_height)
        metrics = calculate_posture_metrics(landmarks, ideal_landmarks)
        real_measurements = calculate_real_world_dimensions(landmarks, frame_width, frame_height, height_input)
        chair_specs = calculate_chair_dimensions(real_measurements)

        st.subheader("Posture vs. Ideal")
        st.plotly_chart(
            create_side_by_side_comparison(landmarks, ideal_landmarks, frame_width, frame_height),
            use_container_width=True,
        )

        st.subheader("Posture metrics")
        c1, c2, c3 = st.columns(3)
        c1.metric("Back angle", f"{metrics['back_angle']:.1f}°", "target 90°")
        c2.metric("Knee angle", f"{metrics['knee_angle']:.1f}°", "target 90°")
        c3.metric("Neck forward lean", f"{metrics['neck_forward_lean']:.1f}%")

        st.subheader("Recommended chair dimensions (cm)")
        st.json({k: round(v, 1) for k, v in chair_specs.items()})

        st.download_button(
            "Download chair spec (JSON)",
            data=json.dumps({k: round(v, 1) for k, v in chair_specs.items()}, indent=2),
            file_name=f"seat_chair_specs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
