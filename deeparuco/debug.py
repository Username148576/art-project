"""
Debug 腳本：對比 demo.py 和包裝器的輸出
"""

import cv2
import numpy as np
import sys
import os

# 添加路徑
sys.path.insert(0, 'deeparuco')
sys.path.insert(0, '.')

from deeparuco_detector import DeepArucoDetector

def test_original_demo(image_path):
    """使用原始 demo.py 的邏輯"""
    print("\n" + "="*60)
    print("Testing ORIGINAL demo.py logic")
    print("="*60)
    
    import tensorflow as tf
    from impl.aruco import find_id
    from impl.heatmaps import pos_from_heatmap
    from impl.losses import weighted_loss
    from impl.utils import marker_from_corners, ordered_corners
    from tensorflow.keras.models import load_model
    from ultralytics import YOLO
    
    norm = lambda x: (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)
    
    model_dir = "./models"
    
    # Load models
    detector = YOLO(f"{model_dir}/det_luma_bc_s.pt")
    regressor = load_model(
        f"{model_dir}/reg_hmap_8.h5",
        custom_objects={"weighted_loss": weighted_loss},
    )
    decoder = load_model(f"{model_dir}/dec_new.h5")
    
    @tf.function(reduce_retracing=True)
    def refine_corners(crops):
        return regressor(crops)
    
    @tf.function(reduce_retracing=True)
    def decode_markers(markers):
        return decoder(markers)
    
    # Load image
    pic = cv2.imread(image_path)
    
    # Detect markers
    detections = detector(pic, verbose=False, iou=0.5, conf=0.03)[0].cpu().boxes
    
    print(f"[DEMO] YOLO detections: {len(detections)}")
    
    if not len(detections):
        print("[DEMO] No detections!")
        return
    
    # Expanded bboxes
    xyxy = [
        [
            int(max(det[0] - (0.2 * (det[2] - det[0]) + 0.5), 0)),
            int(max(det[1] - (0.2 * (det[3] - det[1]) + 0.5), 0)),
            int(min(det[2] + (0.2 * (det[2] - det[0]) + 0.5), pic.shape[1] - 1)),
            int(min(det[3] + (0.2 * (det[3] - det[1]) + 0.5), pic.shape[0] - 1)),
        ]
        for det in [
            [int(val) for val in det.xyxy.cpu().numpy()[0]] for det in detections
        ]
    ]
    
    # Crop and normalize
    crops_ori = [
        cv2.resize(pic[det[1] : det[3], det[0] : det[2]], (64, 64)) for det in xyxy
    ]
    
    crops = [norm(crop) for crop in crops_ori]
    
    # Refine corners
    corners = refine_corners(np.array(crops)).numpy()
    
    print(f"[DEMO] After corner refinement: {corners.shape[0]} crops")
    
    # Convert to (x, y) pairs
    area = 75
    kp_params = cv2.SimpleBlobDetector_Params()
    kp_params.filterByArea = True
    kp_params.minArea = area * 0.8
    kp_params.maxArea = area * 1.2
    kp_detector = cv2.SimpleBlobDetector_create(kp_params)
    
    corners = [
        [(x, y) for x, y in zip(*pos_from_heatmap(pred, kp_detector))]
        for pred in corners
    ]
    
    # Check how many have 4 corners
    corner_counts = [len(cs) for cs in corners]
    print(f"[DEMO] Corner counts per detection: {corner_counts}")
    
    # Discard detections if less than 4 corners
    keep = [len(cs) == 4 for cs in corners]
    print(f"[DEMO] Kept detections (4 corners): {sum(keep)}/{len(keep)}")
    
    reorg = [
        (det, crop, cs)
        for det, crop, cs, k in zip(xyxy, crops_ori, corners, keep)
        if k == True
    ]
    
    if not len(reorg):
        print("[DEMO] No detections after corner filtering!")
        return
    
    xyxy, crops_ori, corners = zip(*reorg)
    
    # Ensure corners are ordered
    corners = [
        ordered_corners([c[0] for c in cs], [c[1] for c in cs]) for cs in corners
    ]
    
    # Extract markers
    markers = []
    for crop, cs in zip(crops_ori, corners):
        marker = marker_from_corners(crop, cs, 32)
        markers.append(norm(cv2.cvtColor(marker, cv2.COLOR_BGR2GRAY)))
    
    # Get ids
    decoder_out = np.round(decode_markers(np.array(markers)).numpy())
    ids_and_dists = [find_id(out) for out in decoder_out]
    
    print(f"\n[DEMO] Final results:")
    for i, (marker_id, dist) in enumerate(ids_and_dists):
        print(f"  Marker {i}: ID={marker_id}, distance={dist}")
    
    print(f"\n[DEMO] Total detected markers: {len(ids_and_dists)}")
    print(f"[DEMO] IDs: {[id_val for id_val, _ in ids_and_dists]}")
    
    return ids_and_dists


def test_wrapper(image_path):
    """使用包裝器"""
    print("\n" + "="*60)
    print("Testing WRAPPER")
    print("="*60)
    
    detector = DeepArucoDetector(threshold=9)
    
    image = cv2.imread(image_path)
    corners, ids, confs = detector.detect(image)
    
    print(f"\n[WRAPPER] Final results:")
    print(f"  Detected markers: {len(ids)}")
    print(f"  IDs: {ids}")
    print(f"  Confidences: {confs}")
    
    return ids, confs


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python debug_detector.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # 測試原始版本
    demo_results = test_original_demo(image_path)
    
    # 測試包裝器
    wrapper_results = test_wrapper(image_path)
    
    # 對比
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    
    if demo_results:
        demo_ids = [id_val for id_val, _ in demo_results]
        demo_dists = [dist for _, dist in demo_results]
        
        print(f"Demo IDs:    {demo_ids}")
        print(f"Demo dists:  {demo_dists}")
    
    if wrapper_results[0]:
        print(f"Wrapper IDs: {wrapper_results[0]}")
        print(f"Wrapper conf: {wrapper_results[1]}")