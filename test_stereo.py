import cv2
import matplotlib.pyplot as plt
import numpy as np
import gtsam
import glob
#import open3d as o3d
from tqdm import tqdm
import pyvista as pv

# https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset - outdoors4 Euroc / DSO 512x512 dataset
left_images_path = "./data/reduced_outdoors4_0/*.png" 
right_images_path = "./data/reduced_outdoors4_1/*.png" 
N_FRAMES = 100
min_features = 1350 # If the number of tracked features drops below this, new features will be detected and added to the tracking set
min_points = 50  # Minimum number of inliers required to attempt PnP registration for a frame
max_new_points = 100 # Maximum number of new points for triangulation
last_triang_idx = 1 # Index of the last frame for which triangulation has been perfomed
FIRST_FRAME = 0 # First image index

fast = cv2.FastFeatureDetector_create(threshold=12, nonmaxSuppression=True)

# Tracking state 
next_feature_id = 0  # unique ID counter
left_tracked_points = {}  # {id: (x,y)}
tracks_per_frame = []  # list of dicts: [{id: (x,y)}, ...]

# First camera intrinsics
fx, fy = 190.97847715128717, 190.9733070521226
cx, cy = 254.93170605935475, 256.8974428996504
Kleft = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float64)
# First camera distortion coefficients (equidistant model)
left_dist_coeffs = np.array([0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
    0.00020293673591811182], dtype=np.float64)

# Second camera intrinsics
fx, fy = 190.44236969414825, 190.4344384721956
cx, cy = 252.59949716835982, 254.91723064636983
Kright = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float64)
# Second camera distortion coefficients (equidistant model)
right_dist_coeffs = np.array([0.0034003170790442797, 0.001766278153469831, -0.00266312569781606,
    0.0003299517423931039], dtype=np.float64)

img_size = (512, 512)

# First camera pose (world frame)
Rleft = np.eye(3)
tleft = np.zeros((3, 1))

# Second camera pose with respect to the first one
Rright = np.array([[0.9999994457734953, -0.0008233639921576076, -0.0006561436136444361],
    [0.0007916877528168117, 0.9988994619156757, -0.04689603624058988],
    [0.0006940340102242531, 0.04689549078870055, 0.9988995601463054]])
tright = np.array([-0.10106110275180535, -0.0019764575873431013, -0.0011756424802046581]).reshape(3, 1)

R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
    Kleft, left_dist_coeffs,
    Kright, right_dist_coeffs,
    img_size,
    Rright, tright,
    flags=cv2.CALIB_ZERO_DISPARITY
)
Kleft_new = np.array([[P1[0,0], 0, P1[0,2]],
    [0, P1[1,1], P1[1,2]],
    [0, 0, 1]])

map1_l, map2_l = cv2.fisheye.initUndistortRectifyMap(
    Kleft, left_dist_coeffs, R1, P1, img_size, cv2.CV_32FC1
)

map1_r, map2_r = cv2.fisheye.initUndistortRectifyMap(
    Kright, right_dist_coeffs, R2, P2, img_size, cv2.CV_32FC1
)


# Detect new features using FAST and assign IDs
def detect_new_features(img, existing_ids):
    global next_feature_id
    keypoints = fast.detect(img, None)
    new_pts = []
    new_ids = []
    for kp in keypoints:
        x, y = kp.pt
        new_pts.append([x, y])
        new_ids.append(next_feature_id)
        left_tracked_points[next_feature_id] = (x, y)
        next_feature_id += 1
    return np.array(new_pts, dtype=np.float32).reshape(-1, 1, 2), new_ids

# Track keypoints using Lucas-Kanade optical flow between two subsequent frames
def keypoints_tracking(prev_img, current_img, prev_pts, prev_ids):
    # Track previous points with optical flow
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_img, current_img, prev_pts, None)
    status = status.flatten()

    # Keep only successfully tracked points
    good_new = next_pts[status == 1]
    good_old = prev_pts[status == 1]
    good_ids = [pid for pid, st in zip(prev_ids, status) if st == 1]

    # Update positions
    for pid, pt in zip(good_ids, good_new):
        left_tracked_points[pid] = pt

    # If features drop below threshold, add new ones
    if  len(good_new) < min_features:
        new_pts, new_ids = detect_new_features(current_img, set(good_ids))
        good_new = np.vstack([good_new.reshape(-1, 1, 2), new_pts])
        good_ids.extend(new_ids)

    return good_new, good_ids


def plot_stereo_matches(left_img, right_img, left_pts, left_ids, right_pts, right_ids, max_draw=1000):
    """
    Visualize stereo correspondences between left and right images.

    Args:
        left_img: left image (grayscale or color)
        right_img: right image (grayscale or color)
        left_pts: Nx1x2 array of left points
        left_ids: list of IDs for left points
        right_pts: Mx1x2 array of right points
        right_ids: list of IDs for right points
        max_draw: max number of matches to draw (for clarity)
    """
    import random

    # Convert to color if grayscale
    if len(left_img.shape) == 2:
        left_img = cv2.cvtColor(left_img, cv2.COLOR_GRAY2BGR)
    if len(right_img.shape) == 2:
        right_img = cv2.cvtColor(right_img, cv2.COLOR_GRAY2BGR)

    # Create canvas (side by side)
    h1, w1 = left_img.shape[:2]
    h2, w2 = right_img.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)

    canvas[:h1, :w1] = left_img
    canvas[:h2, w1:w1 + w2] = right_img

    # Build dict for quick lookup
    left_dict = {pid: pt.ravel() for pid, pt in zip(left_ids, left_pts)}
    right_dict = {pid: pt.ravel() for pid, pt in zip(right_ids, right_pts)}

    # Find common IDs (matches)
    common_ids = list(set(left_dict.keys()) & set(right_dict.keys()))

    if len(common_ids) == 0:
        print("No stereo correspondences found.")
        return canvas

    # Optionally subsample for readability
    if len(common_ids) > max_draw:
        common_ids = random.sample(common_ids, max_draw)

    # Draw matches
    for pid in common_ids:
        pt_left = left_dict[pid]
        pt_right = right_dict[pid]

        x1, y1 = int(pt_left[0]), int(pt_left[1])
        x2, y2 = int(pt_right[0]) + w1, int(pt_right[1])  # shift right image

        color = tuple(np.random.randint(0, 255, 3).tolist())

        cv2.circle(canvas, (x1, y1), 3, color, -1)
        cv2.circle(canvas, (x2, y2), 3, color, -1)
        cv2.line(canvas, (x1, y1), (x2, y2), color, 1)

    return canvas

def filter_stereo_by_disparity(left_pts, left_ids, right_pts, right_ids, min_disp=1.5, max_disp=100):
    """
    Filters stereo correspondences based on disparity.

    Args:
        left_pts: Nx1x2 array (left image points)
        left_ids: list of IDs for left points
        right_pts: Mx1x2 array (right image points)
        right_ids: list of IDs for right points
        min_disp: minimum disparity threshold (remove far points)
        max_disp: optional maximum disparity (remove outliers)

    Returns:
        filt_left_pts, filt_left_ids, filt_right_pts, filt_right_ids
    """

    left_dict = {pid: pt.ravel() for pid, pt in zip(left_ids, left_pts)}
    right_dict = {pid: pt.ravel() for pid, pt in zip(right_ids, right_pts)}

    common_ids = list(set(left_dict.keys()) & set(right_dict.keys()))

    filt_left = []
    filt_right = []
    filt_ids = []

    for pid in common_ids:
        xl, yl = left_dict[pid]
        xr, yr = right_dict[pid]

        disparity = xl - xr  # rectified → horizontal only

        if min_disp < disparity < max_disp:
            filt_left.append([xl, yl])
            filt_right.append([xr, yr])
            filt_ids.append(pid)

    if len(filt_ids) == 0:
        return None, [], None, []

    filt_left = np.array(filt_left, dtype=np.float32).reshape(-1, 1, 2)
    filt_right = np.array(filt_right, dtype=np.float32).reshape(-1, 1, 2)

    return filt_left, filt_ids, filt_right, filt_ids

def main():
    # Load and sort images
    left_image_files = sorted(glob.glob(left_images_path))[FIRST_FRAME:(N_FRAMES*1 + FIRST_FRAME):1]
    if not left_image_files:
         RuntimeError("No images found in folder!")
    print(f"Images loaded: {len(left_image_files)}")

    right_image_files = sorted(glob.glob(right_images_path))[FIRST_FRAME:(N_FRAMES*1 + FIRST_FRAME):1]
    if not right_image_files:
         RuntimeError("No images found in folder!")
    print(f"Images loaded: {len(right_image_files)}")
    
    # Keypoints detection using the first frame 
    left_prev_img = cv2.imread(left_image_files[0], cv2.IMREAD_GRAYSCALE)
    left_prev_img  = cv2.remap(left_prev_img,  map1_l, map2_l, cv2.INTER_LINEAR)
    prev_pts, prev_ids = detect_new_features(left_prev_img, set())
    print(f"{len(prev_ids)} detected features")


    # img_keypoints = cv2.drawKeypoints(left_prev_img, prev_pts, None, color=(255, 0, 255))
    # cv2.imshow("Keypoints", img_keypoints)
    # cv2.waitKey(0)

    frame_idx = 1
    # Keypoints tracking throughout the frames sequence (both temporal and stereo tracking)
    for left_image_name, right_image_name in zip(tqdm(left_image_files[1:N_FRAMES]), tqdm(right_image_files[0:N_FRAMES-1])):
        left_frame = cv2.imread(left_image_name, cv2.IMREAD_GRAYSCALE)
        left_frame  = cv2.remap(left_frame,  map1_l, map2_l, cv2.INTER_LINEAR)
        right_frame = cv2.imread(right_image_name, cv2.IMREAD_GRAYSCALE)
        right_frame  = cv2.remap(right_frame,  map1_r, map2_r, cv2.INTER_LINEAR)
        # Temporal tracking in the left camera
        good_new, good_ids = keypoints_tracking(left_prev_img, left_frame, prev_pts, prev_ids)
        print(f'Temporal tracking: {len(good_ids)} tracked features in frame {frame_idx}')
        # Stereo tracking
        tracked_pts, tracked_ids = keypoints_tracking(left_prev_img, right_frame, prev_pts, prev_ids)
        print(f'Stereo tracking: {len(tracked_ids)} tracked features in frame {frame_idx - 1}')
        # Store previous frame's tracks
        tracks_per_frame.append({"left": {pid: pt.ravel() for pid, pt in zip(prev_ids, prev_pts)}, "right": {pid: pt.ravel() for pid, pt in zip(tracked_ids, tracked_pts)}})
        
        # vis = plot_stereo_matches(
        #         left_prev_img,
        #         right_frame,
        #         prev_pts,
        #         prev_ids,
        #         tracked_pts,
        #         tracked_ids
        # )

        # cv2.imshow("Stereo Matches", vis)
        # cv2.waitKey(0)

        # Update for next frame
        left_prev_img = left_frame
        prev_pts = good_new.reshape(-1, 1, 2)
        prev_ids = good_ids
        frame_idx += 1

    #Last frame stereo tracking
    last_right_frame = cv2.imread(right_image_files[N_FRAMES-1], cv2.IMREAD_GRAYSCALE)
    tracked_pts, tracked_ids = keypoints_tracking(left_prev_img, last_right_frame, prev_pts, prev_ids)
    tracks_per_frame.append({"left": {pid: pt.ravel() for pid, pt in zip(prev_ids, prev_pts)}, "right": {pid: pt.ravel() for pid, pt in zip(tracked_ids, tracked_pts)}})

    # Filter stereo matches by disparity in order to remove far points
    for frame_idx in range(N_FRAMES-1):
        filt_left, filt_ids, filt_right, _ = filter_stereo_by_disparity(
            left_pts=np.array(list(tracks_per_frame[frame_idx]["left"].values()), dtype=np.float64).reshape(-1, 1, 2),
            left_ids=list(tracks_per_frame[frame_idx]["left"].keys()),
            right_pts=np.array(list(tracks_per_frame[frame_idx]["right"].values()), dtype=np.float64).reshape(-1, 1, 2),
            right_ids=list(tracks_per_frame[frame_idx]["right"].keys()),
            min_disp=1.5,
            max_disp=100
        )
        if filt_left is not None:
            tracks_per_frame[frame_idx]["left"] = {pid: pt.ravel() for pid, pt in zip(filt_ids, filt_left)}
            tracks_per_frame[frame_idx]["right"] = {pid: pt.ravel() for pid, pt in zip(filt_ids, filt_right)}
        else:
            tracks_per_frame[frame_idx]["left"] = {}
            tracks_per_frame[frame_idx]["right"] = {}
        print(f'Frame {frame_idx}: {len(tracks_per_frame[frame_idx]["left"])} stereo correspondences after disparity filtering')
        left_frame = cv2.imread(left_image_files[frame_idx], cv2.IMREAD_GRAYSCALE)
        next_left_frame = cv2.imread(left_image_files[frame_idx+1], cv2.IMREAD_GRAYSCALE)
        right_frame = cv2.imread(right_image_files[frame_idx], cv2.IMREAD_GRAYSCALE)
        vis = plot_stereo_matches(
                    left_frame,
                    right_frame,
                    filt_left,
                    filt_ids,
                    filt_right,
                    filt_ids
        )
        cv2.imshow("Stereo Matches", vis)
        cv2.waitKey(0)

if __name__ == '__main__':
    main()