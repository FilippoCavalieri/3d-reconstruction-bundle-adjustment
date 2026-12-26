import cv2
import matplotlib.pyplot as plt
import numpy as np
import gtsam
import glob
from tqdm import tqdm


# https://cvg.cit.tum.de/data/datasets/mono-dataset - sequence_30 dataset
images_path = "./data/sequence_30/images/*.jpg" 
N_FRAMES = 50
min_features = 1000 # If the number of tracked features drops below this, new features will be detected and added to the tracking set
min_points = 25  # Minimum number of inliers required to attempt PnP registration for a frame
max_new_points = 200 # Maximum number of new points for triangulation
last_triang_idx = 1 # Index of the last frame for which triangulation has been perfomed
FIRST_FRAME = 610 # First image index

fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)

# Tracking state 
next_feature_id = 0  # unique ID counter
tracked_points = {}  # {id: (x,y)}
tracks_per_frame = []  # list of dicts: [{id: (x,y)}, ...]

# Camera intrinsics (https://github.com/JakobEngel/dso#31-dataset-format)
fx, fy = 0.535719308086809 * 1280,	0.669566858850269 * 1024
cx, cy = 0.493248545285398 * 1280 - 0.5,	0.500408664348414 * 1024 - 0.5
K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float64)
# Distortion coefficient (FOV model)
omega = 0.897966326944875


def main():
    # Load and sort images
    image_files = sorted(glob.glob(images_path))[FIRST_FRAME:(N_FRAMES*1 + FIRST_FRAME):1]
    if not image_files:
         RuntimeError("No images found in folder!")
    print(f"Images loaded: {len(image_files)}")
    
    # Keypoints detection using the first frame 
    prev_img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)
    keypoints = fast.detect(prev_img, None)
    img_keypoints = cv2.drawKeypoints(prev_img, keypoints, None, color=(255, 0, 0))
    cv2.imshow("Keypoints", img_keypoints)
    cv2.waitKey(0)

if __name__ == "__main__":
    main()