import cv2
import matplotlib.pyplot as plt
import numpy as np
import gtsam
import glob
from tqdm import tqdm

# https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset - outdoors4 Euroc / DSO 512x512 dataset
left_images_path = "./data/reduced_outdoors4_0/*.png" 
right_images_path = "./data/reduced_outdoors4_1/*.png" 
N_FRAMES = 10
min_features = 750 # If the number of tracked features drops below this, new features will be detected and added to the tracking set
min_points = 25  # Minimum number of inliers required to attempt PnP registration for a frame
max_new_points = 200 # Maximum number of new points for triangulation
keyframe_idx = 0 # Index of the last frame for which triangulation has been perfomed
FIRST_FRAME = 0 # First image index

fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)

# Tracking state 
next_feature_id = 0  # unique ID counter
left_tracked_points = {}  # {id: (x,y)}
tracks_per_frame = []  # list of dicts: [{"left": {id: (x,y)}, "right": {id: (x, y)}}, ...]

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


def register_frame_pnp(tracks_per_frame, frame_idx, points_3d, point_ids, initial_poses):
    global keyframe_idx
    # Build 3D-2D correspondences (just for the left camera)
    pts3d = []
    pts2d = []
    for pid, X in zip(point_ids, points_3d):
        if pid in tracks_per_frame[frame_idx]["left"]:
            pts3d.append(X)
            pts2d.append(tracks_per_frame[frame_idx]["left"][pid])
    if len(pts3d) < 6: # If the number of 3D-2D associations is too low, we can't apply PnP
        raise ValueError(f"Not enough 3D-2D correspondences for frame {frame_idx} registration: {len(pts3d)} found")
    print(f"Frame {frame_idx} - 3D-2D correspondences: {len(pts3d)}")
    pts3d = np.array(pts3d, dtype=np.float64)
    pts2d = np.array(pts2d, dtype=np.float64)

    # Solve PnP with RANSAC (just for the left camera)
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d, pts2d, Kleft_new, distCoeffs=None,
        reprojectionError=1.0, confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    # Keep the previous pose if the RANSAC isn't able to solve PnP
    if not success: 
        return initial_poses[frame_idx-1], None, points_3d, point_ids

    # Convert to rotation matrix
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()

    if len(inliers) > (min_points * 1.2):
        keyframe_idx = frame_idx

    #Triangulate new points if the new (left camera) pose isn't robust (posterior triangulation)
    if len(inliers) < min_points:
        print(f"Frame {frame_idx}: Low PnP inliers ({len(inliers)} < {min_points}). Triangulating new points...")
        
        R_keyframe, t_keyframe = initial_poses[keyframe_idx]
        Pleft = Kleft_new @ np.hstack([R_keyframe, t_keyframe.reshape(3, 1)])
        Pright = P2
        
        common_ids = list(set(tracks_per_frame[keyframe_idx]["left"].keys()) & set(tracks_per_frame[keyframe_idx]["right"].keys()))
        new_common_ids = [pid for pid in common_ids if pid not in point_ids] # Consider only those points not already triangulated

        if(len(new_common_ids) > 0):
            pts_left = np.array([tracks_per_frame[keyframe_idx]["left"][pid] for pid in new_common_ids], dtype=np.float64).reshape(-1, 2)
            pts_right = np.array([tracks_per_frame[keyframe_idx]["right"][pid] for pid in new_common_ids], dtype=np.float64).reshape(-1, 2)
            
            # Rank by pixel displacement
            disp = np.linalg.norm(pts_left - pts_right, axis=1)

            if len(new_common_ids) > max_new_points: 
                idxs = np.argsort(disp)[-max_new_points:]   # keep largest parallax
                pts_left = pts_left[idxs]
                pts_right = pts_right[idxs]
                new_common_ids = np.array(new_common_ids)[idxs].tolist()

            # Triangulate new points
            points_h = cv2.triangulatePoints(Pleft, Pright, pts_left.T, pts_right.T)
            new_points_3d = (points_h[:3] / points_h[3]).T
            
            print(f"Added {len(new_points_3d)} new 3D points from triangulation")
         
            point_ids = np.concatenate([point_ids, new_common_ids])
            points_3d = np.vstack([points_3d, new_points_3d])

            #Second try
            pts3d = []
            pts2d = []
            for pid, X in zip(point_ids, points_3d):
                if pid in tracks_per_frame[frame_idx]["left"]:
                    pts3d.append(X)
                    pts2d.append(tracks_per_frame[frame_idx]["left"][pid])
            if len(pts3d) < 6: # If the number of 3D-2D associations is too low, we can't apply PnP
                raise ValueError(f"Not enough 3D-2D correspondences for frame {frame_idx} registration: {len(pts3d)} found")
            print(f"Frame {frame_idx} - 3D-2D correspondences: {len(pts3d)}")
            pts3d = np.array(pts3d, dtype=np.float64)
            pts2d = np.array(pts2d, dtype=np.float64)

            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d, pts2d, Kleft_new, distCoeffs=None,
                reprojectionError=1.0, confidence=0.999,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.ravel()
            print(f"PnP retry successful. New inliers: {len(inliers)}")
        else:
           print(f"No new common points, skipping triangulation")
    
    # If PnP inliers are still low after triangulation, we consider the pose of the previous frame
    if len(inliers) < min_points:
        print(f"Frame {frame_idx}: PnP inliers still low after triangulation. Using previous frame pose.")
        return initial_poses[frame_idx-1], inliers, points_3d, point_ids
    else:
        return (R, t), inliers, points_3d, point_ids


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
        
        # Update for next frame
        left_prev_img = left_frame
        prev_pts = good_new.reshape(-1, 1, 2)
        prev_ids = good_ids
        frame_idx += 1
    #Last frame stereo tracking
    last_right_frame = cv2.imread(right_image_files[N_FRAMES-1], cv2.IMREAD_GRAYSCALE)
    tracked_pts, tracked_ids = keypoints_tracking(left_prev_img, last_right_frame, prev_pts, prev_ids)
    tracks_per_frame.append({"left": {pid: pt.ravel() for pid, pt in zip(prev_ids, prev_pts)}, "right": {pid: pt.ravel() for pid, pt in zip(tracked_ids, tracked_pts)}})

    '''
    # Keypoints undistortion
    R = np.eye(3)
    Kleft_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(Kleft, left_dist_coeffs, img_size, R, balance=0.0)
    Kright_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(Kright, right_dist_coeffs, img_size, R, balance=0.0)
    
    for frame_idx in range(N_FRAMES):
        for cam in ["left", "right"]:
            pts = np.array(list(tracks_per_frame[frame_idx][cam].values()), dtype=np.float64).reshape(-1, 1, 2)
            if cam == "left":
                undistorted = cv2.fisheye.undistortPoints(pts, Kleft, left_dist_coeffs, R=R, P=Kleft_new).reshape(-1, 2)
            else:
                undistorted = cv2.fisheye.undistortPoints(pts, Kright, right_dist_coeffs, R=R, P=Kright_new).reshape(-1, 2)
            # Update the tracks with undistorted points
            for pid, pt in zip(tracks_per_frame[frame_idx].keys(), undistorted):
                tracks_per_frame[frame_idx][cam][pid] = pt.ravel()

    # Projection matrices
    Pleft = Kleft_new @ np.hstack([Rleft, tleft])
    Pright = Kright_new @ np.hstack([Rright, tright])
    '''
    
    # Filter stereo matches by disparity in order to remove far points
    for frame_idx in range(N_FRAMES):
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


    # Find common points for triangulation between left and right camera in the first image
    common_ids = list(set(tracks_per_frame[0]["left"].keys()) & set(tracks_per_frame[0]["right"].keys()))
    pts1 = np.array([tracks_per_frame[0]["left"][pid] for pid in common_ids], dtype=np.float64).reshape(-1, 2)
    pts2 = np.array([tracks_per_frame[0]["right"][pid] for pid in common_ids], dtype=np.float64).reshape(-1, 2)

    # Triangulate
    points_h = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)

    # Convert from homogeneous to 3D
    points_3d = (points_h[:3] / points_h[3]).T
    points_3d_ids = common_ids

    # Filtering
    valid = np.ones(len(points_3d), dtype=bool)
    valid &= (points_3d[:,2] > 0.1) & (points_3d[:,2] < 40)
    points_3d = points_3d[valid]
    points_3d_ids = np.array(points_3d_ids)[valid].tolist()

    print("3D points stats:")
    print("Z min/max:", points_3d[:,2].min(), points_3d[:,2].max())
    print("Norm mean:", np.mean(np.linalg.norm(points_3d, axis=1)))

    #Left camera poses 
    initial_poses = [(Rleft, tleft)]

    # Compute relative poses for the remaining cameras with PnP
    for idx in tqdm(range(1, N_FRAMES)):
        current_pose, inliers, points_3d, points_3d_ids = register_frame_pnp(tracks_per_frame, idx, points_3d, points_3d_ids, initial_poses)
        initial_poses.append(current_pose)
        if inliers is not None:
            print(f"Registered frame {idx} inliers {len(inliers)}")
        else:
            print(f"Registered frame {idx} with no inliers, using previous pose")


    #Bundle Adjustment factor graph definition
    graph = gtsam.NonlinearFactorGraph()
    initial_values = gtsam.Values()
    baseline = abs(P2[0,3] / P1[0,0]) 
    cal = gtsam.Cal3_S2Stereo(P1[0,0], P1[1,1], 0, P1[0,2], P1[1,2], baseline)


    # Build robust noise model: Robust(Cauchy, Isotropic(sigma))
    base_noise = gtsam.noiseModel.Isotropic.Sigma(3, 1)
    cauchy_mest = gtsam.noiseModel.mEstimator.Cauchy(3)
    robust_noise = gtsam.noiseModel.Robust(cauchy_mest, base_noise)

    # Insert poses
    camera_ids = []
    for idx, pose in enumerate(initial_poses):
        cam_sym = gtsam.symbol('c', idx)
        cam_pose = gtsam.Pose3(gtsam.Rot3(pose[0]), pose[1]).inverse()
        initial_values.insert(cam_sym, cam_pose)
        camera_ids.append(cam_sym)

    # Add a prior on the first pose to fix scale/pose gauge ---
    pose_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6]*6))  # strong prior
    cam_sym = gtsam.symbol('c', 0)
    graph.add(gtsam.PriorFactorPose3(cam_sym, gtsam.Pose3(), pose_prior_noise))

    points_ids = []
    for point_idx, point in zip(points_3d_ids, points_3d):
        # Check if 3d points is seen in at least 3 images
        observations = []
        for img_idx, frame in enumerate(tracks_per_frame):
            if (point_idx in frame["left"]) and (point_idx in frame["right"]):
                observations.append(img_idx)
        if len(observations) < 3:
            continue

        # Add point symbol
        point_sym = gtsam.symbol('p', point_idx)
        initial_values.insert(point_sym, point)
        points_ids.append(point_sym)

        # Add reprojection factors
        for img_idx in observations:
            uL, vL = tracks_per_frame[img_idx]["left"][point_idx]
            uR, vR = tracks_per_frame[img_idx]["right"][point_idx]
            measured = gtsam.StereoPoint2(uL, uR, vL)
            cam_sym = gtsam.symbol('c', img_idx)
            proj_factor = gtsam.GenericStereoFactor3D(measured, robust_noise, cam_sym, point_sym, cal)
            graph.add(proj_factor)

    print(f"Total points inserted {len(points_ids)}")

    # Optimizer parameters 
    params = gtsam.LevenbergMarquardtParams()
    params.setVerbosity("TERMINATION")   # "SILENT", "SUMMARY", "TERMINATION"
    params.setVerbosityLM("TERMINATION")   # "SILENT", "SUMMARY", "TERMINATION"
    params.setMaxIterations(100)
    
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_values, params)
    result = optimizer.optimize() # Optimize
    optimizer.print()

    initial_poses = []
    final_poses = []
    for cam_sym in camera_ids:
        pose_initial = initial_values.atPose3(cam_sym)
        initial_poses.append((pose_initial.translation()[2], -pose_initial.translation()[0]))

        pose_final = result.atPose3(cam_sym)
        final_poses.append((pose_final.translation()[2], -pose_final.translation()[0]))
    initial_poses = np.array(initial_poses)
    final_poses = np.array(final_poses)

    initial_points = []
    final_points = []
    for point_sym in points_ids:
        point_initial = initial_values.atPoint3(point_sym)
        point_final = result.atPoint3(point_sym)
        if np.linalg.norm(point_final) > 50 or point_final[2] < 0:
            continue
        initial_points.append((point_initial[2], -point_initial[0]))
        final_points.append((point_final[2], -point_final[0]))
    initial_points = np.array(initial_points)
    final_points = np.array(final_points)

    plt.figure(figsize=(16,8))
    plt.axis('equal')
    plt.scatter(initial_points[:, 0], initial_points[:, 1], c='magenta', s=1, label='Initial points')
    plt.scatter(final_points[:, 0], final_points[:, 1], c='green', s=1, label='Final points')
    plt.scatter(initial_poses[:, 0], initial_poses[:, 1], c='red', label='Initial poses')
    plt.scatter(final_poses[:, 0], final_poses[:, 1], c='blue', label='Optimized poses')
    plt.legend()
    plt.show()
    

if __name__ == "__main__":
    main()
