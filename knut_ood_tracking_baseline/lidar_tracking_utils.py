import os
import time
import numpy as np
import open3d as o3d

from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN
'''
Code adapted from https://github.com/kmaag/OOD-Tracking and changed with ChatGPT and checked by the authors
'''

# ============================================================
# Configuration
# ============================================================

# 3D clustering:
# Two foreground points are considered neighbors if they are
# within this distance.
#
# IMPORTANT:
# This is in the same physical unit as your PLY coordinates.
#
CLUSTER_EPS = 0.5
# Minimum number of foreground points required for a component.
MIN_POINTS = 10
# Maximum distance between predicted track position and a
# detected component for association.
TRACKING_EPSILON = 2.0
# Number of previous observations used for trajectory prediction.
REG_STEPS = 5
# Keep a track alive if it disappears temporarily.
MAX_MISSED = 3
# Whether to save an additional PLY containing instance IDs.
SAVE_TRACKED_PLY = False

def load_point_cloud(ply_path):
    """
    Load a binary PLY using Open3D Tensor API.

    Expected point attributes:

        positions : N x 3
        class_id  : N x 1

    class_id:
        0 = background
        1 = foreground

    Returns
    -------
    points : (N, 3) float64
    class_id : (N,) int
    """

    pcd = o3d.t.io.read_point_cloud(ply_path)
    if "positions" not in pcd.point:
        raise RuntimeError(f"No 'positions' attribute found in {ply_path}")

    points = pcd.point["positions"].numpy()
    if "class_id" not in pcd.point:
        raise RuntimeError(f"No 'class_id' attribute found in {ply_path}")

    class_id = pcd.point["class_id"].numpy()

    # Open3D may return (N, 1)
    class_id = np.asarray(class_id).reshape(-1)

    points = np.asarray(points, dtype=np.float64)
    class_id = np.asarray(class_id)

    if len(points) != len(class_id):
        raise RuntimeError("Number of points and class_id values do not match.")

    return points, class_id

def get_foreground_points(points, class_id):
    """
    Keep only points where class_id == 1.
    """

    foreground_mask = class_id == 1
    foreground_points = points[foreground_mask]

    return foreground_points, foreground_mask

def segment_foreground(foreground_points, cluster_eps, min_points):
    """
    Segment foreground points into 3D connected components.

    DBSCAN is used because the point cloud is sparse.

    Returns
    -------
    labels : (N,) int32

        0 = noise
        1...N = component IDs
    """

    n_points = len(foreground_points)

    if n_points == 0:
        return np.empty(0, dtype=np.int32)

    if n_points < min_points:
        return np.zeros(n_points, dtype=np.int32)

    db = DBSCAN(eps=cluster_eps,min_samples=min_points, n_jobs=-1)

    db_labels = db.fit_predict(foreground_points)

    # DBSCAN:
    #
    # -1 = noise
    #  0 = first cluster
    #  1 = second cluster
    #
    # We convert to:
    #
    # 0 = noise
    # 1 = first component
    # 2 = second component
    # ...

    labels = np.zeros(n_points,dtype=np.int32)
    valid_labels = np.unique(db_labels[db_labels >= 0])
    for new_id, old_id in enumerate(valid_labels, start=1):
        labels[db_labels == old_id] = new_id

    return labels

def get_components(foreground_points, labels):
    """
    Convert segmentation labels into component dictionaries.
    """

    components = []

    if len(labels) == 0:
        return components

    component_ids = np.unique(labels)

    for component_id in component_ids:

        # 0 = noise
        if component_id == 0:
            continue
        mask = labels == component_id
        if not np.any(mask):
            continue

        component_points = (foreground_points[mask])
        centroid = np.mean(component_points, axis=0)
        bbox_min = np.min(component_points,  axis=0)
        bbox_max = np.max(component_points, axis=0)
        bbox_size = (bbox_max -bbox_min)
        components.append({
            "component_id": int(component_id),
            "points":  component_points,
            "indices":  np.where(mask)[0],
            "centroid":  centroid,
            "bbox_min":  bbox_min,
            "bbox_max": bbox_max,
            "bbox_size": bbox_size,
            "size": len(component_points)
        })

    return components

class Track:

    def __init__(self, track_id, component, frame_idx):

        self.id = int(track_id)
        self.centroid = (component["centroid"].copy())
        self.history = [(frame_idx, self.centroid.copy())]
        self.size = (component["size"])
        self.bbox_min = (component["bbox_min"].copy())
        self.bbox_max = (component["bbox_max"].copy())
        self.bbox_size = (component["bbox_size"].copy())
        self.age = 1
        self.missed = 0

    def update(self, component, frame_idx):

        self.centroid = (component["centroid"].copy())
        self.history.append((frame_idx, self.centroid.copy()))
        self.size = (component["size"])
        self.bbox_min = (component["bbox_min"].copy())
        self.bbox_max = (component["bbox_max"].copy())
        self.bbox_size = (component["bbox_size"].copy())
        self.age += 1
        self.missed = 0

    def predict(self, reg_steps=5):
        """
        Predict the centroid one frame into the future.
        If there is only one observation, return the current
        centroid.
        Otherwise fit independent linear models to x/y/z.
        """
        history = self.history[-reg_steps:]
        if len(history) == 0:
            return None
        if len(history) == 1:
            return history[-1][1].copy()
        times = np.array([h[0] for h in history], dtype=np.float64)
        positions = np.array([h[1] for h in history], dtype=np.float64)
        # Use relative time.
        times = times - times[-1]
        # Next frame.
        prediction_time = 1.0
        prediction = np.zeros(3, dtype=np.float64)

        for dimension in range(3):
            x = times
            y = positions[:, dimension]
            # With two or more observations:
            slope, intercept = np.polyfit(x,y,1)
            prediction[dimension] = (intercept + slope * prediction_time)

        return prediction

def associate_tracks(tracks, components, frame_idx, next_track_id, tracking_epsilon, reg_steps, max_missed):
    """
    Associate current components with existing tracks.
    Association:
        1. Predict track position.
        2. Calculate 3D distances.
        3. Hungarian assignment.
        4. Reject assignments outside tracking_epsilon.
        5. Create new tracks for unmatched components.
        6. Keep unmatched tracks temporarily alive.
    """
    if len(tracks) == 0:
        for component in components:
            component["track_id"] = (next_track_id)
            tracks.append(Track(next_track_id, component,frame_idx))
            next_track_id += 1

        return (tracks, next_track_id)
    if len(components) == 0:
        for track in tracks:
            track.missed += 1

        tracks = [track for track in tracks if track.missed <= max_missed]

        return (tracks, next_track_id)

    predictions = []

    for track in tracks:
        prediction = track.predict(reg_steps)

        predictions.append(prediction)

    predictions = np.asarray(predictions)
    centroids = np.asarray([component["centroid"] for component in components])
    distance_matrix = np.linalg.norm(predictions[:, None, :] - centroids[None, :, :], axis=2)
    track_indices, component_indices = (linear_sum_assignment(distance_matrix))

    matched_tracks = set()
    matched_components = set()

    for track_idx, component_idx in zip(track_indices, component_indices):

        distance = (distance_matrix[track_idx, component_idx])

        if distance > tracking_epsilon:
            continue

        track = tracks[track_idx]
        component = (components[component_idx])
        track.update(component, frame_idx)
        component["track_id"] = (track.id)
        matched_tracks.add(track_idx)
        matched_components.add(component_idx)

    for track_idx, track in enumerate(tracks):
        if track_idx not in matched_tracks:
            track.missed += 1

    # Remove tracks that have been missing
    # for too long.

    tracks = [track for track in tracks if track.missed <= max_missed]

    for component_idx, component in enumerate(components):
        if component_idx in matched_components:
            continue
        # New object
        component["track_id"] = (next_track_id)
        tracks.append(Track(next_track_id, component, frame_idx))
        next_track_id += 1

    return (tracks, next_track_id)

def create_instance_labels(num_points,foreground_mask, foreground_labels, components):
    """
    Create a label for every point in the original PLY.
    Output:

        0 = background
        1..N = tracked instance ID
    """
    instance_labels = np.zeros(num_points, dtype=np.int32)
    # Indices of foreground points
    foreground_indices = np.where(foreground_mask)[0]
    for component in components:
        track_id = component.get("track_id", 0)
        if track_id <= 0:
            continue
        local_indices = (component["indices"])
        global_indices = (foreground_indices[local_indices ])
        instance_labels[global_indices] = track_id

    return instance_labels

def save_instance_labels(output_path, instance_labels):
    """
    Save N labels corresponding to the original N points.
    """
    np.save(output_path, instance_labels)

def save_tracked_ply(input_ply_path, output_ply_path, instance_labels):
    """
    Save a copy of the original PLY with an additional
    'instance_id' point attribute.
    The original positions and class_id are preserved.
    """

    pcd = o3d.t.io.read_point_cloud(input_ply_path)
    instance_tensor = o3d.core.Tensor(instance_labels.reshape(-1, 1), dtype=o3d.core.Dtype.Int32)
    pcd.point["instance_id"] = (instance_tensor)
    o3d.t.io.write_point_cloud(output_ply_path, pcd)

def segments_tracking_3d(base_path, folder_name, save_path, cluster_eps=CLUSTER_EPS, min_points=MIN_POINTS, tracking_epsilon=TRACKING_EPSILON, reg_steps=REG_STEPS, max_missed=MAX_MISSED, save_tracked_ply=SAVE_TRACKED_PLY):
    """
    Track class_id == 1 regions through a sequence of PLY files.
    Input:
        base_path/
            folder_name/
                frame_000000.ply
                frame_000001.ply
                frame_000002.ply
                ...
    Each PLY must contain:
        positions
        class_id
    class_id:
        0 = background
        1 = foreground
    Output:
        save_path/
            folder_name/
                frame_000000.npy
                frame_000001.npy
                ...
    The .npy contains one integer per original point:
        0 = background
        1 = tracked instance 1
        2 = tracked instance 2
        3 = tracked instance 3
        ...
    If save_tracked_ply=True, an additional PLY is created with
    an 'instance_id' attribute.
    """

    print("\n==========================================")
    print("Starting 3D instance tracking:")
    print(folder_name)
    print("==========================================")

    input_folder = os.path.join(base_path,folder_name)
    output_folder = os.path.join(save_path,folder_name)
    os.makedirs(output_folder,  exist_ok=True)

    ply_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(".ply")])
    if len(ply_files) == 0:
        print("No PLY files found in:", input_folder)
        return
    print("Number of frames:", len(ply_files))
    tracks = []
    next_track_id = 1
    for frame_idx, file_name in enumerate(ply_files):
        start_time = time.time()
        input_path = os.path.join(input_folder, file_name)
        points, class_id = (load_point_cloud(input_path))
        foreground_points, foreground_mask = (get_foreground_points(points, class_id))
        labels = segment_foreground(foreground_points, cluster_eps,min_points)
        components = get_components(foreground_points, labels)

        tracks, next_track_id = (associate_tracks(tracks=tracks,components=components,frame_idx=frame_idx,next_track_id=next_track_id,tracking_epsilon=tracking_epsilon,reg_steps=reg_steps,max_missed=max_missed))
        instance_labels = (create_instance_labels(num_points=len(points),foreground_mask=foreground_mask, foreground_labels=labels, components=components))
        output_name = (os.path.splitext(file_name)[0] + ".npy")
        output_path = os.path.join(output_folder, output_name)

        save_instance_labels(output_path, instance_labels)
        if save_tracked_ply:
            ply_output_name = (os.path.splitext(file_name)[0] + "_tracked.ply")
            ply_output_path = os.path.join(output_folder, ply_output_name)
            save_tracked_ply(input_path, ply_output_path,instance_labels)


    print("\n==========================================")
    print("Finished:",folder_name)
    print("==========================================")

