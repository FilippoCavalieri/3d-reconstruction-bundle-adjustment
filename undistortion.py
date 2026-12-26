import cv2
import numpy as np
import glob

images_path = "./data/reduced_outdoors4/1520437859071552825.png" 

# Camera intrinsics
fx, fy = 190.97847715128717, 190.9733070521226
cx, cy = 254.93170605935475, 256.8974428996504
K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float64)
# Distortion coefficients (fisheye)
dist_coeffs = np.array([0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
    0.00020293673591811182], dtype=np.float64)

size = (512, 512)


def main():
    # image_files = sorted(glob.glob(images_path))
    image_files = [images_path]
    img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)
    
   
    R = np.eye(3)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, dist_coeffs, size, R, balance=0.0)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, dist_coeffs, R, Knew, size, cv2.CV_16SC2)
    undistorted_image = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    
    # undistorted_image = cv2.fisheye.undistortImage(img, K, dist_coeffs)
    cv2.imshow("image", undistorted_image)
        
    cv2.waitKey()

if __name__ == "__main__":
    main()


