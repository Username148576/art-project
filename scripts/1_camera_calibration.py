import cv2
import numpy as np
import glob
import os

# chessboard params
object_point = np.zeros((9*6,3), np.float32)
for i in range(6):
    for j in range(9):
        object_point[i*9+j] = (i, j, 0)

objpoints = []  # 3d
imgpoints = []  # 2d

images = glob.glob('data/calibration_sim/*.png')  

print(f"[INFO] Found {len(images)} images for calibration.")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, (9,6), None)

    if ret:
        objpoints.append(object_point)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        imgpoints.append(corners2)

#         cv2.drawChessboardCorners(img, (9,6), corners2, ret)
#         cv2.imshow('Corners', img)
#         cv2.waitKey(100)

# cv2.destroyAllWindows()

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None)

print("\n[INFO] Calibration done.")
print("\nCamera matrix (intrinsic parameters):\n", camera_matrix)
print("\nDistortion coefficients:\n", dist_coeffs.ravel())

np.savez("camera_calibration_sim.npz", 
         camera_matrix=camera_matrix, 
         dist_coeffs=dist_coeffs,
         rvecs=rvecs, 
         tvecs=tvecs)

print("\n[INFO] Calibration parameters saved to 'camera_calibration_sim.npz'")