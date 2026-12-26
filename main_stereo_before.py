import cv2
import matplotlib.pyplot as plt
import numpy as np
import gtsam
import glob
#import open3d as o3d
from tqdm import tqdm
import pyvista as pv

# https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset - outdoors4 Euroc / DSO 512x512 dataset
images_path = "./data/reduced_outdoors4_0/*.png" 
N_FRAMES = 50
min_features = 800 # If the number of tracked features drops below this, new features will be detected and added to the tracking set
min_points = 20  # Minimum number of inliers required to attempt PnP registration for a frame
max_new_points = 500 # Maximum number of new points for triangulation
last_triang_idx = 1 # Index of the last frame for which triangulation has been perfomed
FIRST_FRAME = 0 # First image index

fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)

# Tracking state 
next_feature_id = 0  # unique ID counter
tracked_points = {}  # {id: (x,y)}
tracks_per_frame = []  # list of dicts: [{id: (x,y)}, ...]

img_size = (512, 512)
# Camera intrinsics
fx, fy = 190.97847715128717, 190.9733070521226
cx, cy = 254.93170605935475, 256.8974428996504
K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float64)
# Distortion coefficients (fisheye)
dist_coeffs = np.array([0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
    0.00020293673591811182], dtype=np.float64)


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
        tracked_points[next_feature_id] = (x, y)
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
        tracked_points[pid] = pt

    # If features drop below threshold, add new ones
    if  len(good_new) < min_features:
        new_pts, new_ids = detect_new_features(current_img, set(good_ids))
        good_new = np.vstack([good_new.reshape(-1, 1, 2), new_pts])
        good_ids.extend(new_ids)

    # Store current frame's tracks
    tracks_per_frame.append({pid: pt.ravel() for pid, pt in zip(good_ids, good_new)})
    return good_new, good_ids

def compute_essential(tracks_per_frame, i, j, K):
    # Get correspondences by ID
    ids_i = set(tracks_per_frame[i].keys())
    ids_j = set(tracks_per_frame[j].keys())
    common_ids = list(ids_i & ids_j)  # intersection

    if len(common_ids) < 5:
        raise ValueError("Not enough matches to compute Essential matrix")

    pts1 = np.array([tracks_per_frame[i][pid] for pid in common_ids], dtype=np.float32)
    pts2 = np.array([tracks_per_frame[j][pid] for pid in common_ids], dtype=np.float32)

    # Compute essential matrix
    E, inliers = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

    return E, inliers, pts1, pts2, np.array(common_ids)

def pose_recovery(first_camera_idx, second_camera_idx, K):
    E, inliers, pts1, pts2, common_ids = compute_essential(tracks_per_frame, first_camera_idx, second_camera_idx, K)
    inliers = inliers.ravel().astype(bool)
    pts1_inl = pts1[inliers]
    pts2_inl = pts2[inliers]
    common_ids_inl = common_ids[inliers]
    print(f"Essential matrix computed. Inliers: {len(common_ids_inl)}")
    
    print(f"E:\n{E}")

    pts1_inl = np.asarray(pts1_inl, dtype=np.float64).reshape(-1, 2)
    pts2_inl = np.asarray(pts2_inl, dtype=np.float64).reshape(-1, 2)
    num_inliers, R1, t1, mask = cv2.recoverPose(E, pts1_inl, pts2_inl, K)
    print(f"Recovered pose. Inliers: {num_inliers}")

    print(f"c1_R_w:\n{R1}")
    print(f"c1_t_w:\n{t1}")

    return R1, t1, common_ids_inl, pts1_inl, pts2_inl, mask

def register_frame_pnp(tracks_per_frame, frame_idx, points_3d, point_ids, K, initial_poses, last_keyframe_idx):
    global last_triang_idx
    # Triangulate new 3d points every five or more frames (preemptive triangulation)
    # if (frame_idx - last_triang_idx) > 5:
    #     kf_idx = frame_idx - 5
    #     prev_idx = frame_idx - 1
    #     R_kf, t_kf = initial_poses[kf_idx]
    #     R_prev, t_prev = initial_poses[prev_idx]

    #     P_kf = K @ np.hstack([R_kf, np.asarray(t_kf).reshape(3, 1)])
    #     P_prev = K @ np.hstack([R_prev, np.asarray(t_prev).reshape(3, 1)])
        
    #     kf_tracks = tracks_per_frame[kf_idx]
    #     prev_tracks = tracks_per_frame[prev_idx]
    #     common_ids = list(set(kf_tracks.keys()) & set(prev_tracks.keys()))
    #     new_common_ids = [pid for pid in common_ids if pid not in point_ids] # Consider only those points not already triangulated

    #     if(len(new_common_ids) > 0):
    #         pts_kf = np.array([kf_tracks[pid] for pid in new_common_ids], dtype=np.float32).reshape(-1, 2)
    #         pts_prev = np.array([prev_tracks[pid] for pid in new_common_ids], dtype=np.float32).reshape(-1, 2)
                
    #         # Triangulate new points
    #         points_h = cv2.triangulatePoints(P_kf, P_prev, pts_kf.T, pts_prev.T)
    #         new_points_3d = (points_h[:3] / points_h[3]).T
    #         # new_points_3d, new_common_ids, valid_mask = filter_triangulated_points(
    #         #     new_points_3d,
    #         #     np.array(new_common_ids),
    #         #     R_keyframe, t_keyframe,
    #         #     R_curr_initial, t_curr_initial,
    #         #     pts_keyframe, pts_curr,
    #         #     min_parallax=2.0,
    #         #     max_distance=50.0
    #         # )
    #         print(f"Added {len(new_points_3d)} filtered new 3D points from triangulation")
         
    #         point_ids = np.concatenate([point_ids, new_common_ids])
    #         points_3d = np.vstack([points_3d, new_points_3d])

    #         last_triang_idx = frame_idx
    #     else:
    #         print(f"No new common points between frame {kf_idx} and {prev_idx}, skipping triangulation")


    # Build 3D-2D correspondences
    pts3d = []
    pts2d = []
    for pid, X in zip(point_ids, points_3d):
        if pid in tracks_per_frame[frame_idx]:
            pts3d.append(X)
            pts2d.append(tracks_per_frame[frame_idx][pid])
    if len(pts3d) < 6: # If the number of 3D-2D associations is too low, we can't apply PnP
        raise ValueError(f"Not enough 3D-2D correspondences for frame {frame_idx} registration: {len(pts3d)} found")
    print(f"Frame {frame_idx} - 3D-2D correspondences: {len(pts3d)}")
    pts3d = np.array(pts3d, dtype=np.float64)
    pts2d = np.array(pts2d, dtype=np.float64)

    # Solve PnP with RANSAC
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d, pts2d, K, distCoeffs=None,
        reprojectionError=4.0, confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    # Keep the previous pose if the RANSAC isn't able to solve PnP
    if not success: 
        R, t = initial_poses[frame_idx-1]
        return R, t, None, points_3d, point_ids, last_keyframe_idx

    # Convert to rotation matrix
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()

    #Triangulate new points if the new pose isn't robust (posterior triangulation)
    if len(inliers) < min_points:
        print(f"Frame {frame_idx}: Low PnP inliers ({len(inliers)} < {min_points}). Triangulating new points...")
        
        kf_idx = frame_idx - 5 # Keypoint frame
        prev_idx = frame_idx - 1 # Previous frame
        R_kf, t_kf = initial_poses[kf_idx]
        R_prev, t_prev = initial_poses[prev_idx]

        P_kf = K @ np.hstack([R_kf, np.asarray(t_kf).reshape(3, 1)])
        P_prev = K @ np.hstack([R_prev, np.asarray(t_prev).reshape(3, 1)])
        
        kf_tracks = tracks_per_frame[kf_idx]
        prev_tracks = tracks_per_frame[prev_idx]
        common_ids = list(set(kf_tracks.keys()) & set(prev_tracks.keys()))
        new_common_ids = [pid for pid in common_ids if pid not in point_ids] # Consider only those points not already triangulated

        if(len(new_common_ids) > 0):
            pts_kf = np.array([kf_tracks[pid] for pid in new_common_ids], dtype=np.float32).reshape(-1, 2)
            pts_prev = np.array([prev_tracks[pid] for pid in new_common_ids], dtype=np.float32).reshape(-1, 2)
            
            # Rank by pixel displacement
            disp = np.linalg.norm(pts_kf - pts_prev, axis=1)

            if len(new_common_ids) > max_new_points: 
                idxs = np.argsort(disp)[-max_new_points:]   # keep largest parallax
                pts_kf = pts_kf[idxs]
                pts_prev = pts_prev[idxs]
                new_common_ids = np.array(new_common_ids)[idxs].tolist()

            # Triangulate new points
            points_h = cv2.triangulatePoints(P_kf, P_prev, pts_kf.T, pts_prev.T)
            new_points_3d = (points_h[:3] / points_h[3]).T
            # Filtering
            valid = np.ones(len(new_points_3d), dtype=bool)

            # 1. Cheirality (point must be in front of BOTH cameras)
            new_points_3d_cam1 = (R_kf @ new_points_3d.T + t_kf.reshape(3,1)).T
            new_points_3d_cam2 = (R_prev @ new_points_3d.T + t_prev.reshape(3,1)).T
            valid &= (new_points_3d_cam1[:,2] > 0) & (new_points_3d_cam2[:,2] > 0)

            # 2. Depth sanity
            valid &= (new_points_3d[:,2] > 0.1) & (new_points_3d[:,2] < 70)
            

            new_points_3d = new_points_3d[valid]
            new_common_ids = np.array(new_common_ids)[valid].tolist()
            print("New points stats:")
            print("Z min/max:", new_points_3d[:,2].min(), new_points_3d[:,2].max())
            print("Norm mean:", np.mean(np.linalg.norm(new_points_3d, axis=1)))
            print(f"Added {len(new_points_3d)} new 3D points from triangulation")
         
            point_ids = np.concatenate([point_ids, new_common_ids])
            points_3d = np.vstack([points_3d, new_points_3d])

            #Second try
            pts3d = []
            pts2d = []
            for pid, X in zip(point_ids, points_3d):
                if pid in tracks_per_frame[frame_idx]:
                    pts3d.append(X)
                    pts2d.append(tracks_per_frame[frame_idx][pid])
            if len(pts3d) < 6: # If the number of 3D-2D associations is too low, we can't apply PnP
                raise ValueError(f"Not enough 3D-2D correspondences for frame {frame_idx} registration: {len(pts3d)} found")
            print(f"Frame {frame_idx} - 3D-2D correspondences: {len(pts3d)}")
            pts3d = np.array(pts3d, dtype=np.float64)
            pts2d = np.array(pts2d, dtype=np.float64)

            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d, pts2d, K, distCoeffs=None,
                reprojectionError=4.0, confidence=0.999,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.ravel()
            print(f"PnP retry successful. New inliers: {len(inliers)}")
        else:
           print(f"No new common points between frame {kf_idx} and {prev_idx}, skipping triangulation")
    
    # If PnP inliers are still low after triangulation, we consider the pose of the previous frame
    if len(inliers) < min_points:
        print(f"Frame {frame_idx}: PnP inliers still low after triangulation. Using previous frame pose.")
        R, t = initial_poses[frame_idx-1]

    return R, t, inliers, points_3d, point_ids, last_keyframe_idx


def main():
    # Load and sort images
    image_files = sorted(glob.glob(images_path))[FIRST_FRAME:(N_FRAMES*1 + FIRST_FRAME):1]
    if not image_files:
         RuntimeError("No images found in folder!")
    print(f"Images loaded: {len(image_files)}")
    
    # Images undistortion setup
    R = np.eye(3)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, dist_coeffs, img_size, R, balance=0.0)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, dist_coeffs, R, Knew, img_size, cv2.CV_16SC2)

    # Keypoints detection using the first frame 
    prev_img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)
    undistorted_prev_img = cv2.remap(prev_img, map1, map2, interpolation=cv2.INTER_LINEAR)
    prev_pts, prev_ids = detect_new_features(undistorted_prev_img, set())
    tracks_per_frame.append({pid: tuple(pt.ravel()) for pid, pt in zip(prev_ids, prev_pts)})
    print(f"{len(prev_ids)} detected features")

    frame_idx = 1
    # Keypoints tracking throughout the frames sequence
    for fname in tqdm(image_files[1:N_FRAMES]):
        frame = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
        undistorted_frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

        good_new, good_ids = keypoints_tracking(undistorted_prev_img, undistorted_frame, prev_pts, prev_ids)
        print(f'{len(good_ids)} tracked features in frame {frame_idx}')
        # Update for next frame
        undistorted_prev_img = undistorted_frame
        prev_pts = good_new.reshape(-1, 1, 2)
        prev_ids = good_ids
        frame_idx += 1
    
    # Estimate second camera pose with respect to the first one
    R1, t1, common_ids, pts1, pts2, mask = pose_recovery(0, 1, Knew)

    # Projection matrices
    P1 = Knew @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = Knew @ np.hstack([R1, t1])

    # Select only inlier correspondences
    inlier_mask = mask.ravel().astype(bool)
    pts1_inl = pts1[inlier_mask]
    pts2_inl = pts2[inlier_mask]
    common_ids_inl = common_ids[inlier_mask]
    print(f"Inliers: {len(common_ids_inl)}")

    # Triangulate
    points_h = cv2.triangulatePoints(P1, P2, pts1_inl.T, pts2_inl.T)

    # Convert from homogeneous to 3D
    points_3d_ids = common_ids_inl
    points_3d = (points_h[:3] / points_h[3]).T

    # Filtering
    valid = np.ones(len(points_3d), dtype=bool)

    # 2. Depth sanity
    valid &= (points_3d[:,2] > 0.1) & (points_3d[:,2] < 70)
    

    points_3d = points_3d[valid]
    points_3d_ids = np.array(points_3d_ids)[valid].tolist()
    print("New points stats:")
    print("Z min/max:", points_3d[:,2].min(), points_3d[:,2].max())
    print("Norm mean:", np.mean(np.linalg.norm(points_3d, axis=1)))

    initial_poses = [(np.identity(3), np.zeros((3, 1))), (R1, t1)]
    last_keyframe_index = 1

    # Compute relative poses for the remaining cameras with PnP
    for idx in tqdm(range(2, N_FRAMES)):
        R, t, inliers, points_3d, points_3d_ids, last_keyframe_index = register_frame_pnp(tracks_per_frame, idx, points_3d, points_3d_ids, Knew, initial_poses, last_keyframe_index)
        initial_poses.append((R, t))
        if inliers is not None:
            print(f"Registered frame {idx} inliers {len(inliers)}")
        else:
            print(f"Registered frame {idx} with no inliers, using previous pose")
        # print(f"c{idx}_R_W:\n {R} \n c{idx}_t_W: {t}")



    #Bundle Adjustment factor graph definition
    graph = gtsam.NonlinearFactorGraph()
    initial_values = gtsam.Values()
    cal = gtsam.Cal3_S2(Knew[0,0], Knew[1,1], 0, Knew[0,2], Knew[1,2])

    # Build robust noise model: Robust(Cauchy, Isotropic(sigma))
    base_noise = gtsam.noiseModel.Isotropic.Sigma(2, 1)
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
        observations = [(img_idx, pts[point_idx]) for img_idx, pts in enumerate(tracks_per_frame) if point_idx in pts]
        if len(observations) < 3:
            continue

        # Add point symbol
        point_sym = gtsam.symbol('p', point_idx)
        initial_values.insert(point_sym, point)
        points_ids.append(point_sym)

        # Add reprojection factors
        for img_idx, point_2d in observations:
            measured = gtsam.Point2(point_2d[0], point_2d[1])
            cam_sym = gtsam.symbol('c', img_idx)
            proj_factor = gtsam.GenericProjectionFactorCal3_S2(measured, robust_noise, cam_sym, point_sym, cal)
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

    # Keep same scale factor of initial poses
    scale = np.linalg.norm(initial_values.atPose3(camera_ids[-1]).translation()) / np.linalg.norm(result.atPose3(camera_ids[-1]).translation())

    initial_poses = []
    final_poses = []
    for cam_sym in camera_ids:
        pose_initial = initial_values.atPose3(cam_sym)
        initial_poses.append((pose_initial.translation()[2], -pose_initial.translation()[0]))

        pose_final = result.atPose3(cam_sym)
        final_poses.append((scale*pose_final.translation()[2], -scale*pose_final.translation()[0]))
    initial_poses = np.array(initial_poses)
    final_poses = np.array(final_poses)

    initial_points = []
    final_points = []
    for point_sym in points_ids:
        point_initial = initial_values.atPoint3(point_sym)
        point_final = result.atPoint3(point_sym)
        if np.linalg.norm(point_final) > 50/scale or point_final[2] < 0:
            continue
        initial_points.append((point_initial[2], -point_initial[0]))
        final_points.append((scale*point_final[2], -scale*point_final[0]))
    initial_points = np.array(initial_points)
    final_points = np.array(final_points)

    plt.figure(figsize=(16,8))
    plt.scatter(initial_points[:, 0], initial_points[:, 1], c='magenta', s=1, label='Initial points')
    plt.scatter(final_points[:, 0], final_points[:, 1], c='green', s=1, label='Final points')
    plt.scatter(initial_poses[:, 0], initial_poses[:, 1], c='red', label='Initial poses')
    plt.scatter(final_poses[:, 0], final_poses[:, 1], c='blue', label='Optimized poses')
    plt.legend()
    plt.show()
    
if __name__ == "__main__":
    main()
