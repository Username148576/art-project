import numpy as np
import json
import sys
import os
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from mpl_toolkits.mplot3d import Axes3D

# 嘗試載入專案配置，若無則使用預設值
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    import config
    OUTPUT_DIR = getattr(config, 'OUTPUT_DIR', './output')
except Exception:
    OUTPUT_DIR = './output'

class TrajectorySmootherAdvanced:
    """進階軌跡平滑器：處理異常點、補幀、平滑化"""

    def __init__(self, 
                 outlier_threshold=0.5, 
                 velocity_threshold=1, 
                 savgol_window=11, 
                 savgol_order=3, 
                 interpolation='cubic'):
        
        self.outlier_threshold = outlier_threshold
        self.velocity_threshold = velocity_threshold
        self.savgol_window = savgol_window if savgol_window % 2 == 1 else savgol_window + 1
        self.savgol_order = savgol_order
        self.interpolation = interpolation

        print("\n" + "="*70)
        print("TRAJECTORY SMOOTHER - ADVANCED")
        print("="*70)
        print(f"Parameters:")
        print(f" - Outlier threshold: {outlier_threshold} m")
        print(f" - Velocity threshold: {velocity_threshold} m/s")
        print(f" - Savitzky-Golay window: {self.savgol_window}")
        print(f" - Polynomial order: {savgol_order}")
        print(f" - Interpolation: {interpolation}")
        print("="*70 + "\n")

    def load_trajectory(self, json_path):
        """載入軌跡數據"""
        print(f"[1/6] Loading trajectory data: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        frames = data['frames']
        fps = data.get('video_info', {}).get('fps', 30)
        valid_frames = [f for f in frames if f.get('success', False)]
        
        print(f" ✓ Total: {len(frames)} | Valid: {len(valid_frames)} ({len(valid_frames)/len(frames)*100:.1f}%)")
        return data, valid_frames, fps

    def extract_positions(self, valid_frames):
        """提取位置與時間戳記"""
        print(f"[2/6] Extracting position data...")
        frame_indices = np.array([f['frame_idx'] for f in valid_frames])
        timestamps = np.array([f['timestamp'] for f in valid_frames])
        positions = np.array([f['position'] for f in valid_frames])
        return frame_indices, timestamps, positions

    def detect_outliers(self, positions, timestamps):
        """偵測異常點（基於距離與瞬間速度）"""
        print(f"[3/6] Detecting outliers...")
        outliers = np.zeros(len(positions), dtype=bool)

        # 方法1: 突變距離偵測
        for i in range(1, len(positions) - 1):
            dist_prev = np.linalg.norm(positions[i] - positions[i-1])
            dist_next = np.linalg.norm(positions[i] - positions[i+1])
            if dist_prev > self.outlier_threshold and dist_next > self.outlier_threshold:
                outliers[i] = True

        # 方法2: 物理速度偵測
        for i in range(len(positions) - 1):
            dt = timestamps[i+1] - timestamps[i]
            if dt > 0:
                vel = np.linalg.norm(positions[i+1] - positions[i]) / dt
                if vel > self.velocity_threshold:
                    outliers[i] = True
                    outliers[i+1] = True

        n_outliers = np.sum(outliers)
        print(f" ✓ Detected {n_outliers} outliers")
        return outliers

    def remove_outliers(self, frame_indices, timestamps, positions, outliers):
        """移除異常標記點"""
        print(f"[4/6] Removing outliers...")
        mask = ~outliers
        return frame_indices[mask], timestamps[mask], positions[mask]

    def interpolate_missing(self, frame_indices, timestamps, positions, fps):
        """插值補足缺失的幀"""
        print(f"[5/6] Interpolating missing frames...")
        all_indices = np.arange(frame_indices[0], frame_indices[-1] + 1)
        all_timestamps = all_indices / fps
        
        interp_pos = np.zeros((len(all_indices), 3))
        for dim in range(3):
            f = interp1d(timestamps, positions[:, dim], 
                         kind=self.interpolation, fill_value='extrapolate')
            interp_pos[:, dim] = f(all_timestamps)
            
        return all_indices, all_timestamps, interp_pos

    def smooth_trajectory(self, positions):
        """Savitzky-Golay 濾波平滑"""
        print(f"[6/6] Smoothing trajectory...")
        if len(positions) < self.savgol_window:
            return positions
            
        smoothed = np.zeros_like(positions)
        for dim in range(3):
            smoothed[:, dim] = savgol_filter(positions[:, dim], 
                                            self.savgol_window, 
                                            self.savgol_order)
        return smoothed

    def visualize_comparison(self, orig_pos, smooth_pos, orig_idx, smooth_idx, outliers):
        """繪製對比圖"""
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        fig = plt.figure(figsize=(15, 10))
        
        # 3D 軌跡圖
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        ax1.plot(orig_pos[:, 0], orig_pos[:, 1], orig_pos[:, 2], 'r.', alpha=0.3, label='Original')
        ax1.plot(smooth_pos[:, 0], smooth_pos[:, 1], smooth_pos[:, 2], 'b-', label='Smoothed')
        ax1.set_title("3D Trajectory")
        ax1.legend()

        # X 分量隨時間變化
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(orig_idx, orig_pos[:, 0], 'r.', alpha=0.3)
        ax2.plot(smooth_idx, smooth_pos[:, 0], 'b-')
        ax2.set_title("X Position over Time")

        # 速度變化
        ax3 = fig.add_subplot(2, 2, 3)
        v_orig = np.linalg.norm(np.diff(orig_pos, axis=0), axis=1)
        v_smooth = np.linalg.norm(np.diff(smooth_pos, axis=0), axis=1)
        ax3.plot(v_orig, 'r.', alpha=0.3, label='Original Vel')
        ax3.plot(v_smooth, 'g-', label='Smoothed Vel')
        ax3.set_title("Velocity (m/frame)")
        ax3.legend()

        plt.tight_layout()
        save_path = os.path.join(OUTPUT_DIR, 'smoothing_result.png')
        plt.savefig(save_path)
        print(f" ✓ Plot saved to: {save_path}")
        plt.show()

    def process(self, input_path, output_path):
        """執行完整流程"""
        data, valid_frames, fps = self.load_trajectory(input_path)
        if len(valid_frames) < self.savgol_window:
            print("Error: Not enough data points.")
            return

        f_idx, ts, pos = self.extract_positions(valid_frames)
        outliers = self.detect_outliers(pos, ts)
        
        c_idx, c_ts, c_pos = self.remove_outliers(f_idx, ts, pos, outliers)
        i_idx, i_ts, i_pos = self.interpolate_missing(c_idx, c_ts, c_pos, fps)
        
        s_pos = self.smooth_trajectory(i_pos)

        # 封裝結果
        res_map = {int(idx): p.tolist() for idx, p in zip(i_idx, s_pos)}
        for f in data['frames']:
            idx = f['frame_idx']
            if idx in res_map:
                f['position'] = res_map[idx]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
            
        print(f"\n✓ Success! Saved to {output_path}")
        self.visualize_comparison(pos, s_pos, f_idx, i_idx, outliers)

def main():
    if len(sys.argv) < 2:
        print("Usage: python script.py <input.json>")
        return

    input_json = sys.argv[1]
    output_json = input_json.replace('.json', '_smoothed.json')

    smoother = TrajectorySmootherAdvanced()
    smoother.process(input_json, output_json)

if __name__ == '__main__':
    main()