"""
專案配置檔
在這裡修改所有重要參數
"""

import numpy as np

# ============================================================
# MARKER 配置（重要！根據你們的實際佈局修改）
# ============================================================

# Marker 的世界座標（單位：公尺）
# 格式：{marker_id: [x, y, z]}
# 建議：設定一個 marker 為原點 (0, 0, 0)，其他相對於它
MARKER_WORLD_POSITIONS = {
    0: np.array([0.0, 0.0, 0.0]),
    1: np.array([1.0, 1.4, 0.0]),
    2: np.array([2.0, 0.0, 0.0]),
    3: np.array([3.0, 1.4, 0.0]),
    4: np.array([4.0, 0.0, 0.0]),
    5: np.array([5.0, 1.4, 0.0]),
    6: np.array([6.0, 0.0, 0.0]),
}

# Marker 實際大小（公尺）
# 如果所有 markers 大小相同，設定一個值
# 如果不同，改成 dict: {marker_id: size}
MARKER_SIZE = 0.3  # 20cm

# 最少需要幾個 markers 才能估計位姿
# 建議：至少 3 個，4 個以上更穩定
MIN_MARKERS_FOR_POSE = 4


# ============================================================
# DeepArUco++ 偵測參數
# ============================================================

# 模型目錄
DEEPARUCO_MODEL_DIR = 'deeparuco/models'

# 使用的模型（通常不需要改）
DETECTOR_MODEL = 'det_luma_bc_s'      # YOLO detector
REGRESSOR_MODEL = 'reg_hmap_8'        # Corner refinement
DECODER_MODEL = 'dec_new'             # ID decoder

# 偵測閾值
DETECTION_THRESHOLD = 5                # ID 解碼距離閾值（越小越嚴格）
                                       # 建議範圍：5-15
                                       # < threshold: 綠色（高信心）
                                       # >= threshold: 紅色（低信心）

# YOLO 參數
YOLO_CONFIDENCE = 0.03                 # YOLO 信心度閾值
YOLO_IOU = 0.5                         # YOLO IOU 閾值


# ============================================================
# 相機校正
# ============================================================

# 棋盤格參數（用於相機校正）
CHESSBOARD_SIZE = (9, 6)              # 內角點數量 (寬, 高)
CHESSBOARD_SQUARE_SIZE = 1.0          # 方格大小（任意單位，通常設 1.0）

# 校正檔案路徑
CALIBRATION_FILE = 'output/calibration_sim.npz'


# ============================================================
# 影片處理
# ============================================================

# 是否在輸出影片上繪製座標軸
DRAW_AXES = False

# 座標軸長度（相對於 marker 大小的倍數）
AXIS_LENGTH_SCALE = 0.5

# 影片輸出格式
VIDEO_CODEC = 'mp4v'                  # 'mp4v' 或 'avc1'


# ============================================================
# 視覺化參數
# ============================================================

# 圖片 DPI
VISUALIZATION_DPI = 300

# 動畫參數
ANIMATION_FPS = 30                    # GIF 幀率
# ANIMATION_INTERVAL = 50               # 動畫間隔（毫秒）

# 軌跡線顏色和樣式
TRAJECTORY_COLOR = 'blue'
TRAJECTORY_LINEWIDTH = 2

# 起點和終點標記
START_MARKER_COLOR = 'green'
END_MARKER_COLOR = 'red'
MARKER_POSITION_COLOR = 'purple'


# ============================================================
# 路徑配置
# ============================================================

# 資料路徑
DATA_DIR = 'data'
CALIBRATION_IMAGES_DIR = f'{DATA_DIR}/calibration'
VIDEO_INPUT_DIR = f'{DATA_DIR}/videos'

# 輸出路徑
OUTPUT_DIR = 'output'
VISUALIZATION_DIR = f'{OUTPUT_DIR}/visualizations'


# ============================================================
# 進階選項
# ============================================================

# 是否顯示詳細 debug 資訊
VERBOSE = False

# 處理影片時的幀跳過（加速處理）
# 1 = 處理每一幀，2 = 每 2 幀處理一次
FRAME_SKIP = 1

# GPU 設定
USE_GPU = True                        # 是否使用 GPU
GPU_DEVICE = 0                        # GPU 編號（如果有多個 GPU）


# ============================================================
# 驗證配置
# ============================================================

def validate_config():
    """驗證配置是否正確"""
    errors = []
    
    # 檢查 marker 配置
    if len(MARKER_WORLD_POSITIONS) < MIN_MARKERS_FOR_POSE:
        errors.append(f"Need at least {MIN_MARKERS_FOR_POSE} markers, got {len(MARKER_WORLD_POSITIONS)}")
    
    if MARKER_SIZE <= 0:
        errors.append("MARKER_SIZE must be > 0")
    
    # 檢查路徑
    import os
    if not os.path.exists(DEEPARUCO_MODEL_DIR):
        errors.append(f"DeepArUco model directory not found: {DEEPARUCO_MODEL_DIR}")
    
    if errors:
        print("[ERROR] Configuration errors:")
        for err in errors:
            print(f"  - {err}")
        return False
    
    return True


def print_config_summary():
    """顯示配置摘要"""
    print("\n" + "="*70)
    print("CONFIGURATION SUMMARY")
    print("="*70)
    print(f"\nMarker Configuration:")
    print(f"  Total markers: {len(MARKER_WORLD_POSITIONS)}")
    print(f"  Marker IDs: {sorted(MARKER_WORLD_POSITIONS.keys())}")
    print(f"  Marker size: {MARKER_SIZE} m")
    print(f"  Min markers for pose: {MIN_MARKERS_FOR_POSE}")
    
    print(f"\nMarker Positions:")
    for mid in sorted(MARKER_WORLD_POSITIONS.keys()):
        pos = MARKER_WORLD_POSITIONS[mid]
        print(f"  Marker {mid}: [{pos[0]:6.2f}, {pos[1]:6.2f}, {pos[2]:6.2f}] m")
    
    print(f"\nDetection Parameters:")
    print(f"  Threshold: {DETECTION_THRESHOLD}")
    print(f"  YOLO confidence: {YOLO_CONFIDENCE}")
    print(f"  YOLO IOU: {YOLO_IOU}")
    
    print(f"\nPaths:")
    print(f"  Calibration file: {CALIBRATION_FILE}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Model directory: {DEEPARUCO_MODEL_DIR}")
    
    print("="*70 + "\n")


if __name__ == '__main__':
    # 測試配置
    print_config_summary()
    if validate_config():
        print("[OK] Configuration is valid!")
    else:
        print("[ERROR] Please fix configuration errors!")