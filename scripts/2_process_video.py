"""
主程式：處理影片並生成軌跡
使用 DeepArUco++ 偵測 markers 並估計相機位姿
"""

import cv2
import numpy as np
import json
import sys
import os
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R_

# 添加專案路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# 導入配置和工具
import config
from utils.deeparuco_detector import DeepArucoDetector


class PoseEstimator:
    """相機位姿估計器"""
    
    def __init__(self, camera_matrix, dist_coeffs, marker_positions, marker_size):
        """
        Args:
            camera_matrix: 相機內參矩陣
            dist_coeffs: 畸變係數
            marker_positions: Dict of {marker_id: [x, y, z]}
            marker_size: Marker 大小（公尺）
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.marker_positions = marker_positions
        self.marker_size = marker_size
    
    def estimate_pose(self, corners_list, ids_list):
        """
        估計相機位姿
        
        Args:
            corners_list: List of marker corners
            ids_list: List of marker IDs
            
        Returns:
            success, position, euler_angles, rvec, tvec, used_marker_ids
        """
        
        object_points = []
        image_points = []
        used_markers = []
        
        # 收集所有可用的 3D-2D 對應點
        for corners, marker_id in zip(corners_list, ids_list):
            if marker_id not in self.marker_positions:
                continue
            
            # Marker 在世界座標系中的位置
            marker_center = self.marker_positions[marker_id]
            cx, cy, cz = marker_center
            half = self.marker_size / 2
            
            # Marker 的 4 個角點（3D）

            # use deeparuco
            marker_3d = np.array([
                [cx - half, cy + half, cz],  # 左上
                [cx - half, cy - half, cz],  # 左下
                [cx + half, cy - half, cz],  # 右下
                [cx + half, cy + half, cz],  # 右上
            ], dtype=np.float32)

            # use aruco
            # marker_3d = np.array([
            #     [cx - half, cy + half, cz],  # 左上
            #     [cx + half, cy + half, cz],  # 右上
            #     [cx + half, cy - half, cz],  # 右下
            #     [cx - half, cy - half, cz],  # 左下
            # ], dtype=np.float32)
            
            object_points.extend(marker_3d)
            image_points.extend(corners.reshape(-1, 2))
            used_markers.append(marker_id)
        
        # 檢查是否有足夠的 markers
        if len(used_markers) < config.MIN_MARKERS_FOR_POSE:
            return False, None, None, None, None, []
        
        object_points = np.array(object_points, dtype=np.float32)
        image_points = np.array(image_points, dtype=np.float32)
        
        # 使用 PnP 求解相機位姿
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return False, None, None, None, None, []
        
        # 計算相機在世界座標系中的位置
        R_mat, _ = cv2.Rodrigues(rvec)
        camera_position = -R_mat.T @ tvec
        camera_position = camera_position.ravel()
        
        # 計算歐拉角
        euler_angles = R_.from_matrix(R_mat).as_euler('xyz', degrees=True)
        
        return True, camera_position, euler_angles, rvec, tvec, used_markers
    
    def draw_axes(self, image, rvec, tvec, axis_length=None):
        """
        在圖片上繪製座標軸
        
        Args:
            image: 輸入圖片
            rvec, tvec: 旋轉和平移向量
            axis_length: 座標軸長度
            
        Returns:
            繪製後的圖片
        """
        if axis_length is None:
            axis_length = self.marker_size * config.AXIS_LENGTH_SCALE
        
        output = image.copy()
        
        # 在第一個已知 marker 上繪製座標軸
        for marker_id, pos in self.marker_positions.items():
            # 定義座標軸的 3D 點
            axis_points = np.float32([
                pos,                              # 原點
                pos + [axis_length, 0, 0],       # X 軸
                pos + [0, axis_length, 0],       # Y 軸
                pos + [0, 0, axis_length],       # Z 軸
            ])
            
            # 投影到圖像
            img_points, _ = cv2.projectPoints(
                axis_points, rvec, tvec,
                self.camera_matrix, self.dist_coeffs
            )
            img_points = img_points.reshape(-1, 2).astype(int)
            
            # 繪製座標軸
            origin = tuple(img_points[0])
            cv2.line(output, origin, tuple(img_points[1]), (0, 0, 255), 3)  # X: 紅
            cv2.line(output, origin, tuple(img_points[2]), (0, 255, 0), 3)  # Y: 綠
            cv2.line(output, origin, tuple(img_points[3]), (255, 0, 0), 3)  # Z: 藍
            
            break  # 只畫第一個
        
        return output


class MarkerTracker:
    """完整的 Marker 追蹤系統"""
    
    def __init__(self):
        """初始化追蹤系統"""
        print("\n" + "="*70)
        print("MARKER TRACKING SYSTEM")
        print("="*70)
        
        # 載入相機校正
        self._load_calibration()
        
        # 初始化 DeepArUco 偵測器
        self._init_detector()
        
        # 初始化位姿估計器
        self._init_pose_estimator()
        
        print("="*70 + "\n")
    
    def _load_calibration(self):
        """載入相機校正參數"""
        print(f"\n[1/3] Loading camera calibration...")
        print(f"      File: {config.CALIBRATION_FILE}")
        
        if not os.path.exists(config.CALIBRATION_FILE):
            print(f"\n[ERROR] Calibration file not found!")
            print(f"[INFO] Please run: python scripts/1_camera_calibration.py")
            sys.exit(1)
        
        calib_data = np.load(config.CALIBRATION_FILE)
        self.camera_matrix = calib_data['camera_matrix']
        self.dist_coeffs = calib_data['dist_coeffs']
        
        print(f"      ✓ Loaded successfully")
        print(f"      Focal length: fx={self.camera_matrix[0,0]:.1f}, fy={self.camera_matrix[1,1]:.1f}")
    
    def _init_detector(self):
        """初始化 DeepArUco 偵測器"""
        print(f"\n[2/3] Loading DeepArUco++ detector...")
        print(f"      Model directory: {config.DEEPARUCO_MODEL_DIR}")
        
        try:
            self.detector = DeepArucoDetector(
                model_dir=config.DEEPARUCO_MODEL_DIR,
                detector_name=config.DETECTOR_MODEL,
                regressor_name=config.REGRESSOR_MODEL,
                decoder_name=config.DECODER_MODEL,
                threshold=config.DETECTION_THRESHOLD,
                yolo_conf=config.YOLO_CONFIDENCE,
                yolo_iou=config.YOLO_IOU,
            )
            print(f"      ✓ DeepArUco++ ready")
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            print(f"[INFO] Please ensure DeepArUco++ models are in: {config.DEEPARUCO_MODEL_DIR}")
            sys.exit(1)
    
    def _init_pose_estimator(self):
        """初始化位姿估計器"""
        print(f"\n[3/3] Initializing pose estimator...")
        print(f"      Marker size: {config.MARKER_SIZE} m")
        print(f"      Known markers: {sorted(config.MARKER_WORLD_POSITIONS.keys())}")
        print(f"      Min markers for pose: {config.MIN_MARKERS_FOR_POSE}")
        
        self.pose_estimator = PoseEstimator(
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            marker_positions=config.MARKER_WORLD_POSITIONS,
            marker_size=config.MARKER_SIZE
        )
        
        print(f"      ✓ Pose estimator ready")
    
    def process_frame(self, frame):
        """
        處理單幀
        
        Args:
            frame: 輸入幀
            
        Returns:
            output_frame: 處理後的幀
            frame_data: 幀數據 dict
        """
        
        output_frame = frame.copy()
        frame_data = {'success': False}
        
        # 偵測 markers

        # use aruco
        # aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        # detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        # corners, npids, rejected = detector.detectMarkers(frame)
        # ids = npids.tolist()
        # ids = [id[0] for id in ids]
        
        # use deeparuco
        corners, ids, confidences = self.detector.detect(frame)
        
        if len(ids) > 0:
            # 繪製偵測結果

            # use deeparuco
            output_frame = self.detector.draw_detections(
                output_frame, corners, ids, confidences
            )

            # use aruco keep empty
            
            # 估計位姿
            success, pos, euler, rvec, tvec, used_ids = self.pose_estimator.estimate_pose(
                corners, ids
            )
            
            if success:
                # 繪製座標軸
                if config.DRAW_AXES:
                    output_frame = self.pose_estimator.draw_axes(
                        output_frame, rvec, tvec
                    )
                
                # 顯示資訊
                info_y = 30
                cv2.putText(
                    output_frame,
                    f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] m",
                    (10, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                
                info_y += 30
                cv2.putText(
                    output_frame,
                    f"Markers: {len(used_ids)}/{len(ids)} used",
                    (10, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                
                info_y += 30
                cv2.putText(
                    output_frame,
                    f"IDs: {ids}",
                    (10, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                # 儲存數據
                frame_data.update({
                    'success': True,
                    'position': pos.tolist(),
                    'euler_angles': euler.tolist(),
                    'detected_ids': ids,
                    'used_ids': used_ids,
                    'num_detected': len(ids),
                    'num_used': len(used_ids)
                })
            else:
                # 位姿估計失敗
                cv2.putText(
                    output_frame,
                    f"Insufficient markers: {len(ids)} detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    output_frame,
                    f"Need >= {config.MIN_MARKERS_FOR_POSE} known markers",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )
                
                frame_data.update({
                    'detected_ids': ids,
                    'num_detected': len(ids)
                })
        
        return output_frame, frame_data
    
    def process_video(self, video_path, output_video_path, output_json_path):
        """處理影片"""
        
        print("\n" + "="*70)
        print("PROCESSING VIDEO")
        print("="*70)
        print(f"\nInput:  {video_path}")
        print(f"Output: {output_video_path}")
        print(f"Data:   {output_json_path}")
        
        # 開啟影片
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"\n[ERROR] Cannot open video: {video_path}")
            return None
        
        # 影片資訊
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n[INFO] Video properties:")
        print(f"       Resolution: {width}x{height}")
        print(f"       FPS: {fps}")
        print(f"       Total frames: {total_frames}")
        print(f"       Duration: {total_frames/fps:.1f} seconds")
        
        # 建立輸出影片
        fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_CODEC)
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        # 軌跡數據
        trajectory = {
            'video_info': {
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames,
                'duration': total_frames / fps,
                'marker_positions': {k: v.tolist() for k, v in config.MARKER_WORLD_POSITIONS.items()},
                'marker_size': config.MARKER_SIZE,
                'min_markers_for_pose': config.MIN_MARKERS_FOR_POSE,
            },
            'frames': []
        }
        
        # 處理每一幀
        frame_idx = 0
        success_count = 0
        
        print(f"\n[INFO] Processing frames...")
        pbar = tqdm(total=total_frames, desc="Progress", unit="frame")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 處理幀
            output_frame, frame_data = self.process_frame(frame)
            
            # 添加幀資訊
            frame_data['frame_idx'] = frame_idx
            frame_data['timestamp'] = frame_idx / fps
            
            if frame_data['success']:
                success_count += 1
            
            # 寫入影片
            out.write(output_frame)
            trajectory['frames'].append(frame_data)
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        out.release()
        
        # 儲存軌跡數據
        with open(output_json_path, 'w') as f:
            json.dump(trajectory, f, indent=2)
        
        # 顯示統計
        print("\n" + "="*70)
        print("PROCESSING COMPLETE")
        print("="*70)
        print(f"\n[STATISTICS]")
        print(f"  Total frames: {total_frames}")
        print(f"  Successful pose estimation: {success_count} ({success_count/total_frames*100:.1f}%)")
        print(f"  Failed frames: {total_frames - success_count}")
        
        print(f"\n[OUTPUT FILES]")
        print(f"  Video: {output_video_path}")
        print(f"  Data:  {output_json_path}")
        
        if success_count == 0:
            print(f"\n[WARNING] No successful pose estimations!")
            print(f"[INFO] Possible issues:")
            print(f"  - Not enough markers visible (need >= {config.MIN_MARKERS_FOR_POSE})")
            print(f"  - Marker IDs not in config.MARKER_WORLD_POSITIONS")
            print(f"  - Poor lighting or marker quality")
        
        print("="*70 + "\n")
        
        return trajectory


def main():
    """主程式"""
    
    if len(sys.argv) < 2:
        print("\nUsage: python 2_process_video.py <video_path>")
        print("\nExample:")
        print("  python scripts/2_process_video.py data/videos/recording.mp4")
        print()
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"\n[ERROR] Video not found: {video_path}")
        sys.exit(1)
    
    # 驗證配置
    config.print_config_summary()
    if not config.validate_config():
        print("\n[ERROR] Configuration validation failed!")
        print("[INFO] Please check config.py")
        sys.exit(1)
    
    # 準備輸出路徑
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_video = os.path.join(config.OUTPUT_DIR, f"{video_name}_detected.mp4")
    output_json = os.path.join(config.OUTPUT_DIR, "trajectory.json")
    
    # 初始化並處理
    tracker = MarkerTracker()
    trajectory = tracker.process_video(video_path, output_video, output_json)
    
    if trajectory and trajectory['frames']:
        success_count = sum(1 for f in trajectory['frames'] if f['success'])
        
        if success_count > 0:
            print("\n" + "="*70)
            print("NEXT STEP")
            print("="*70)
            print("\nVisualize the trajectory:")
            print("  python scripts/3_visualize.py")
            print("\nOr view the output video:")
            print(f"  {output_video}")
            print("="*70 + "\n")
        else:
            print("\n[WARNING] No successful frames to visualize")
            print("[INFO] Check the output video to see detection results")


if __name__ == '__main__':
    main()