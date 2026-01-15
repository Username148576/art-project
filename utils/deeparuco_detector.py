"""
DeepArUco++ 偵測器包裝器
完全按照原始 demo.py 的實作
"""

import cv2
import numpy as np
import tensorflow as tf
import sys
import os

# 添加 deeparuco 到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'deeparuco'))

from impl.aruco import find_id
from impl.heatmaps import pos_from_heatmap
from impl.losses import weighted_loss
from impl.utils import marker_from_corners, ordered_corners
from tensorflow.keras.models import load_model
from ultralytics import YOLO


# Normalization function
norm = lambda x: (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)


class DeepArucoDetector:
    """
    DeepArUco++ 偵測器
    完全按照 demo.py 的流程
    """
    
    def __init__(self, 
                 model_dir='deeparuco/models',
                 detector_name='det_luma_bc_s',
                 regressor_name='reg_hmap_8',
                 decoder_name='dec_new',
                 threshold=5,
                 yolo_conf=0.03,
                 yolo_iou=0.5):
        """
        初始化 DeepArUco++ 偵測器
        
        Args:
            model_dir: 模型目錄路徑
            detector_name: YOLO detector 模型名稱
            regressor_name: Corner refinement 模型名稱
            decoder_name: ID decoder 模型名稱
            threshold: 解碼後的距離閾值（用於標記顏色，不過濾結果）
            yolo_conf: YOLO confidence threshold
            yolo_iou: YOLO IOU threshold
        """
        print(f"[INFO] Loading DeepArUco++ models from {model_dir}...")
        
        self.model_dir = model_dir
        self.threshold = threshold
        self.yolo_conf = yolo_conf
        self.yolo_iou = yolo_iou
        self.regressor_name = regressor_name
        self.regressor_type = regressor_name.split('_')[1]  # 'hmap' or 'baseline'
        
        # Load YOLO detector
        print(f"[INFO] Loading YOLO detector: {detector_name}.pt")
        self.detector = YOLO(f"{model_dir}/{detector_name}.pt")
        
        # Load corner regressor
        print(f"[INFO] Loading corner regressor: {regressor_name}.h5")
        self.regressor = load_model(
            f"{model_dir}/{regressor_name}.h5",
            custom_objects={"weighted_loss": weighted_loss}
        )
        
        # Load ID decoder
        print(f"[INFO] Loading ID decoder: {decoder_name}.h5")
        self.decoder = load_model(f"{model_dir}/{decoder_name}.h5")
        
        # Use tf.function for better performance
        @tf.function(reduce_retracing=True)
        def refine_corners(crops):
            return self.regressor(crops)
        
        @tf.function(reduce_retracing=True)
        def decode_markers(markers):
            return self.decoder(markers)
        
        self._refine_corners_fn = refine_corners
        self._decode_markers_fn = decode_markers
        
        # Keypoint detector for heatmap-based regressor
        if self.regressor_type == 'hmap':
            area = 75  # Expected area of corner blobs
            kp_params = cv2.SimpleBlobDetector_Params()
            kp_params.filterByArea = True
            kp_params.minArea = area * 0.8
            kp_params.maxArea = area * 1.2
            self.kp_detector = cv2.SimpleBlobDetector_create(kp_params)
        
        print("[INFO] DeepArUco++ detector ready!")
    
    def detect(self, image, verbose=False):
        """
        偵測圖片中的 ArUco markers
        完全按照 demo.py 的流程
        
        Args:
            image: 輸入圖片 (BGR)
            verbose: 是否顯示詳細資訊
            
        Returns:
            corners: List of marker corners, shape [(4, 2), ...]
            ids: List of marker IDs
            dists: List of distances (confidence metric)
        """
        
        # Step 1: YOLO detection
        detections = self.detector(
            image, 
            verbose=False, 
            iou=self.yolo_iou, 
            conf=self.yolo_conf
        )[0].cpu().boxes
        
        if verbose:
            print(f"[DEBUG] YOLO detections: {len(detections)}")
        
        if not len(detections):
            return [], [], []
        
        # Step 2: Expand bounding boxes (20% padding)
        xyxy = [
            [
                int(max(det[0] - (0.2 * (det[2] - det[0]) + 0.5), 0)),
                int(max(det[1] - (0.2 * (det[3] - det[1]) + 0.5), 0)),
                int(min(det[2] + (0.2 * (det[2] - det[0]) + 0.5), image.shape[1] - 1)),
                int(min(det[3] + (0.2 * (det[3] - det[1]) + 0.5), image.shape[0] - 1)),
            ]
            for det in [
                [int(val) for val in det.xyxy.cpu().numpy()[0]] for det in detections
            ]
        ]
        
        # Step 3: Crop and resize to 64x64
        crops_ori = [
            cv2.resize(image[det[1]:det[3], det[0]:det[2]], (64, 64))
            for det in xyxy
        ]
        
        # Step 4: Normalize (except for baseline regressor)
        if self.regressor_name != 'reg_baseline':
            crops = [norm(crop) for crop in crops_ori]
        else:
            crops = crops_ori.copy()
        
        # Step 5: Refine corners
        corners_pred = self._refine_corners_fn(np.array(crops)).numpy()
        
        if verbose:
            print(f"[DEBUG] After corner refinement: {corners_pred.shape}")
        
        # Step 6: Extract corner coordinates
        if self.regressor_type == 'hmap':
            # Heatmap-based: detect blobs
            corners = [
                [(x, y) for x, y in zip(*pos_from_heatmap(pred, self.kp_detector))]
                for pred in corners_pred
            ]
            
            if verbose:
                corner_counts = [len(cs) for cs in corners]
                print(f"[DEBUG] Corner counts: {corner_counts}")
            
            # Filter: only keep detections with exactly 4 corners
            keep = [len(cs) == 4 for cs in corners]
            
            if verbose:
                print(f"[DEBUG] Kept (4 corners): {sum(keep)}/{len(keep)}")
            
            if not any(keep):
                return [], [], []
            
            # Reorganize
            reorg = [
                (det, crop, cs)
                for det, crop, cs, k in zip(xyxy, crops_ori, corners, keep)
                if k == True
            ]
            
            xyxy, crops_ori, corners = zip(*reorg)
            xyxy = list(xyxy)
            crops_ori = list(crops_ori)
            corners = list(corners)
        else:
            # Direct regression: reshape to (x, y) pairs
            corners = [
                [(pred[i], pred[i+1]) for i in range(0, 8, 2)]
                for pred in corners_pred
            ]
        
        # Step 7: Order corners consistently
        corners = [
            ordered_corners([c[0] for c in cs], [c[1] for c in cs])
            for cs in corners
        ]
        
        # Step 8: Extract rectified markers
        markers = []
        for crop, cs in zip(crops_ori, corners):
            marker = marker_from_corners(crop, cs, 32)
            marker_gray = cv2.cvtColor(marker, cv2.COLOR_BGR2GRAY)
            markers.append(norm(marker_gray))
        
        # Step 9: Decode IDs
        decoder_out = np.round(self._decode_markers_fn(np.array(markers)).numpy())
        ids_and_dists = [find_id(out) for out in decoder_out]
        ids = [id_val for id_val, _ in ids_and_dists]
        dists = [dist for _, dist in ids_and_dists]
        
        if verbose:
            print(f"[DEBUG] Decoded markers:")
            for i, (marker_id, dist) in enumerate(ids_and_dists):
                print(f"  [{i}] ID={marker_id}, dist={dist}")
        
        # Step 10: Convert corners to absolute image coordinates
        absolute_corners = []
        for det, cs in zip(xyxy, corners):
            width = det[2] - det[0]
            height = det[3] - det[1]
            
            # cs is a list of 8 values [x0, y0, x1, y1, x2, y2, x3, y3]
            abs_corners = []
            for i in range(0, 8, 2):
                x = det[0] + cs[i] * width
                y = det[1] + cs[i + 1] * height
                abs_corners.append([x, y])
            
            absolute_corners.append(np.array(abs_corners, dtype=np.float32))
        
        # Step 11: Filter by threshold
        # 只保留 dist < threshold 的結果
        filtered_results = [
            (corner, marker_id, dist)
            for corner, marker_id, dist in zip(absolute_corners, ids, dists)
            if dist < self.threshold
        ]
        
        if verbose:
            print(f"[DEBUG] Before filtering: {len(ids)} markers")
            print(f"[DEBUG] After filtering (dist < {self.threshold}): {len(filtered_results)} markers")
        
        if not filtered_results:
            return [], [], []
        
        # Unpack filtered results
        filtered_corners, filtered_ids, filtered_dists = zip(*filtered_results)
        
        return list(filtered_corners), list(filtered_ids), list(filtered_dists)
        
        # 注意：demo.py 不過濾結果，只用顏色標記
        # 所以我們返回所有偵測結果
        
        # return absolute_corners, ids, dists
    
    def draw_detections(self, image, corners, ids, dists):
        """
        在圖片上繪製偵測結果
        完全按照 demo.py 的方式
        
        Args:
            image: 輸入圖片
            corners: Marker corners
            ids: Marker IDs
            dists: Distances (confidence metric)
            
        Returns:
            繪製後的圖片
        """
        output = image.copy()
        line_width = 2
        
        for cs, marker_id, dist in zip(corners, ids, dists):
            # 根據 distance 選擇顏色
            # dist >= threshold: 紅色 (低信心度)
            # dist < threshold: 綠色 (高信心度)
            if dist >= self.threshold:
                color = (0, 0, 255)  # Red
            else:
                color = (0, 255, 0)  # Green
            
            # 繪製 marker 輪廓
            for i in range(4):
                p1 = tuple(cs[i].astype(int))
                p2 = tuple(cs[(i+1) % 4].astype(int))
                cv2.line(output, p1, p2, color, line_width, cv2.LINE_AA)
            
            # 繪製 ID
            center = cs.mean(axis=0).astype(int)
            cv2.putText(
                output, 
                str(marker_id),
                tuple(center - [10, -5]),
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.75, 
                color,
                line_width, 
                cv2.LINE_AA
            )
        
        return output


def test_detector():
    """測試偵測器"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python deeparuco_detector.py <image_path> [output_path]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "detection_result.jpg"
    
    # 讀取圖片
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        sys.exit(1)
    
    print(f"[INFO] Image size: {image.shape}")
    
    # 初始化偵測器
    detector = DeepArucoDetector(threshold=5)
    
    # 偵測
    print("\n[INFO] Detecting markers...")
    corners, ids, dists = detector.detect(image, verbose=True)
    
    print(f"\n[INFO] Detection results:")
    print(f"  Total markers detected: {len(ids)}")
    print(f"  IDs: {ids}")
    print(f"  Distances: {dists}")
    
    # 統計
    good_detections = sum(1 for d in dists if d < detector.threshold)
    print(f"  Good detections (dist < {detector.threshold}): {good_detections}")
    print(f"  Suspicious detections (dist >= {detector.threshold}): {len(ids) - good_detections}")
    
    # 繪製結果
    output = detector.draw_detections(image, corners, ids, dists)
    
    # 儲存
    cv2.imwrite(output_path, output)
    print(f"\n[INFO] Result saved to: {output_path}")


if __name__ == '__main__':
    test_detector()