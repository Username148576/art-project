"""
視覺化軌跡
自動生成所有視覺化圖表
每10個frame採樣一次以優化顯示
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def load_trajectory(json_path):
    """載入軌跡數據"""
    with open(json_path, 'r') as f:
        return json.load(f)


def extract_positions(trajectory, sample_rate=10):
    """提取有效位置並採樣"""
    positions = []
    timestamps = []
    frame_indices = []
    
    for frame in trajectory['frames']:
        if frame.get('success', False):
            positions.append(frame['position'])
            timestamps.append(frame['timestamp'])
            frame_indices.append(frame['frame_idx'])
    
    if not positions:
        return None, None, None
    
    # 轉換為numpy陣列
    positions = np.array(positions)
    timestamps = np.array(timestamps)
    frame_indices = np.array(frame_indices)
    
    # 每N個frame採樣一次
    sampled_positions = positions[::sample_rate]
    sampled_timestamps = timestamps[::sample_rate]
    sampled_indices = frame_indices[::sample_rate]
    
    print(f"[INFO] Original positions: {len(positions)}")
    print(f"[INFO] Sampled positions (every {sample_rate} frames): {len(sampled_positions)}")
    
    return sampled_positions, sampled_timestamps, positions


def create_3d_plot(positions, marker_positions, output_path, full_positions=None):
    """3D 軌跡圖"""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 如果有完整軌跡,用淡色顯示完整路徑
    if full_positions is not None:
        ax.plot(full_positions[:, 0], full_positions[:, 1], full_positions[:, 2],
               color='lightblue', linewidth=1, alpha=0.3, label='Full trajectory')
    
    # 採樣後的軌跡(較粗、較明顯)
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
           config.TRAJECTORY_COLOR, linewidth=config.TRAJECTORY_LINEWIDTH, 
           label='Sampled trajectory', alpha=0.8)
    
    # 在採樣點上標記
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
              c=config.TRAJECTORY_COLOR, s=50, alpha=0.6, marker='o')
    
    # 起點終點
    ax.scatter(*positions[0], c=config.START_MARKER_COLOR, s=300, 
              marker='o', label='Start', edgecolors='black', linewidths=2)
    ax.scatter(*positions[-1], c=config.END_MARKER_COLOR, s=300,
              marker='X', label='End', edgecolors='black', linewidths=2)
    
    # Markers
    for mid, pos in marker_positions.items():
        ax.scatter(*pos, c=config.MARKER_POSITION_COLOR, s=400,
                  marker='s', edgecolors='black', linewidths=2)
        ax.text(pos[0], pos[1], pos[2] + 0.1, f'M{mid}',
               fontsize=10, ha='center')
    
    # 地面網格
    x_range = [positions[:, 0].min() - 0.5, positions[:, 0].max() + 0.5]
    y_range = [positions[:, 1].min() - 0.5, positions[:, 1].max() + 0.5]
    xx, yy = np.meshgrid(np.linspace(*x_range, 10), np.linspace(*y_range, 10))
    zz = np.zeros_like(xx)
    ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
    
    ax.set_xlabel('X (meters)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z (meters)', fontsize=12, fontweight='bold')
    ax.set_title('Camera Trajectory - 3D View (Sampled every 10 frames)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.view_init(elev=20, azim=45)
    
    plt.savefig(output_path, dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_path}")
    plt.close()


def create_top_view(positions, marker_positions, output_path, full_positions=None):
    """俯視圖"""
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 完整軌跡(淡色)
    if full_positions is not None:
        ax.plot(full_positions[:, 0], full_positions[:, 1], 
               color='lightblue', linewidth=1, alpha=0.3, label='Full trajectory')
    
    # 採樣軌跡
    ax.plot(positions[:, 0], positions[:, 1], config.TRAJECTORY_COLOR,
           linewidth=config.TRAJECTORY_LINEWIDTH, label='Sampled trajectory', alpha=0.8)
    
    # 採樣點
    ax.scatter(positions[:, 0], positions[:, 1], c=config.TRAJECTORY_COLOR,
              s=50, alpha=0.6, marker='o')
    
    ax.scatter(positions[0, 0], positions[0, 1], c=config.START_MARKER_COLOR,
              s=300, marker='o', label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax.scatter(positions[-1, 0], positions[-1, 1], c=config.END_MARKER_COLOR,
              s=300, marker='X', label='End', edgecolors='black', linewidths=2, zorder=5)
    
    for mid, pos in marker_positions.items():
        ax.scatter(pos[0], pos[1], c=config.MARKER_POSITION_COLOR, s=500,
                  marker='s', edgecolors='black', linewidths=2, zorder=5)
        ax.text(pos[0], pos[1] + 0.15, f'Marker {mid}', fontsize=11,
               ha='center', fontweight='bold')
    
    ax.set_xlabel('X (meters)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=13, fontweight='bold')
    ax.set_title('Camera Trajectory - Top View (Sampled every 10 frames)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axis('equal')
    ax.legend(fontsize=11)
    
    plt.savefig(output_path, dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_path}")
    plt.close()


def create_side_view(positions, output_path, full_positions=None):
    """側視圖"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    distances = np.sqrt(positions[:, 0]**2 + positions[:, 1]**2)
    heights = positions[:, 2]
    
    # 完整軌跡(淡色)
    if full_positions is not None:
        full_distances = np.sqrt(full_positions[:, 0]**2 + full_positions[:, 1]**2)
        full_heights = full_positions[:, 2]
        ax.plot(full_distances, full_heights, color='lightblue',
               linewidth=1, alpha=0.3, label='Full trajectory')
    
    # 採樣軌跡
    ax.plot(distances, heights, config.TRAJECTORY_COLOR,
           linewidth=config.TRAJECTORY_LINEWIDTH, label='Sampled trajectory', alpha=0.8)
    
    # 採樣點
    ax.scatter(distances, heights, c=config.TRAJECTORY_COLOR,
              s=50, alpha=0.6, marker='o')
    
    ax.scatter(distances[0], heights[0], c=config.START_MARKER_COLOR,
              s=300, marker='o', label='Start', edgecolors='black', linewidths=2)
    ax.scatter(distances[-1], heights[-1], c=config.END_MARKER_COLOR,
              s=300, marker='X', label='End', edgecolors='black', linewidths=2)
    
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='Ground')
    
    ax.set_xlabel('Distance from origin (meters)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Height (meters)', fontsize=13, fontweight='bold')
    ax.set_title('Camera Trajectory - Side View (Sampled every 10 frames)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11)
    
    plt.savefig(output_path, dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_path}")
    plt.close()


def create_animation(positions, marker_positions, output_path, sample_rate=10):
    """動畫 (使用採樣後的位置,但保持原本速度)"""
    print(f"[INFO] Creating animation (this may take a while)...")
    
    fig = plt.figure(figsize=(16, 8))
    
    # 3D view
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122)
    
    # 初始化
    line1, = ax1.plot([], [], [], config.TRAJECTORY_COLOR, linewidth=2)
    point1, = ax1.plot([], [], [], 'ro', markersize=12)
    
    line2, = ax2.plot([], [], config.TRAJECTORY_COLOR, linewidth=2)
    point2, = ax2.plot([], [], 'ro', markersize=12)
    
    # Markers
    for mid, pos in marker_positions.items():
        ax1.scatter(*pos, c=config.MARKER_POSITION_COLOR, s=300, marker='s')
        ax2.scatter(pos[0], pos[1], c=config.MARKER_POSITION_COLOR, s=300, marker='s')
    
    # 設定範圍
    margin = 0.5
    ax1.set_xlim([positions[:, 0].min()-margin, positions[:, 0].max()+margin])
    ax1.set_ylim([positions[:, 1].min()-margin, positions[:, 1].max()+margin])
    ax1.set_zlim([0, positions[:, 2].max()+margin])
    
    ax2.set_xlim([0-margin, 7+margin])
    ax2.set_ylim([-4-margin, 3+margin])
    # ax2.axis('equal')
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D View')
    ax1.view_init(elev=20, azim=45)
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top View')
    ax2.grid(True, alpha=0.3)
    
    def init():
        line1.set_data([], [])
        line1.set_3d_properties([])
        point1.set_data([], [])
        point1.set_3d_properties([])
        line2.set_data([], [])
        point2.set_data([], [])
        return line1, point1, line2, point2
    
    def update(frame):
        line1.set_data(positions[:frame+1, 0], positions[:frame+1, 1])
        line1.set_3d_properties(positions[:frame+1, 2])
        point1.set_data([positions[frame, 0]], [positions[frame, 1]])
        point1.set_3d_properties([positions[frame, 2]])
        
        line2.set_data(positions[:frame+1, 0], positions[:frame+1, 1])
        point2.set_data([positions[frame, 0]], [positions[frame, 1]])
        
        return line1, point1, line2, point2
    
    # 調整動畫速度以配合採樣率
    # 如果採樣率是10，interval和fps都要乘以10來維持原本速度
    adjusted_interval = 1 / config.ANIMATION_FPS * sample_rate
    adjusted_fps = config.ANIMATION_FPS / sample_rate
    
    print(f"[INFO] Animation settings: interval={adjusted_interval}ms, fps={adjusted_fps:.1f}")
    
    anim = animation.FuncAnimation(fig, update, init_func=init,
                                  frames=len(positions), 
                                  interval=adjusted_interval,
                                  blit=True, repeat=True)
    
    anim.save(output_path, writer='pillow', fps=adjusted_fps, dpi=100)
    print(f"[OK] Saved: {output_path}")
    plt.close()


def main():
    # 載入軌跡
    json_path = f"{config.OUTPUT_DIR}/trajectory.json"
    
    if not os.path.exists(json_path):
        print(f"[ERROR] Trajectory file not found: {json_path}")
        print(f"[INFO] Please run: python scripts/2_process_video.py <video>")
        sys.exit(1)
    
    print(f"[INFO] Loading trajectory: {json_path}")
    trajectory = load_trajectory(json_path)
    
    # 設定採樣率
    SAMPLE_RATE = 10
    
    sampled_positions, sampled_timestamps, full_positions = extract_positions(trajectory, SAMPLE_RATE)
    
    if sampled_positions is None:
        print("[ERROR] No valid positions found!")
        sys.exit(1)
    
    print(f"[INFO] Duration: {sampled_timestamps[-1]:.1f} seconds")
    
    # Marker positions
    marker_positions = {int(k): np.array(v) for k, v in 
                       trajectory['video_info']['marker_positions'].items()}
    
    # Create visualizations
    os.makedirs(config.VISUALIZATION_DIR, exist_ok=True)
    
    print("\n[INFO] Creating visualizations...")
    
    create_3d_plot(sampled_positions, marker_positions, 
                  f"{config.VISUALIZATION_DIR}/trajectory_3d.png",
                  full_positions=full_positions)
    
    create_top_view(sampled_positions, marker_positions,
                   f"{config.VISUALIZATION_DIR}/trajectory_top.png",
                   full_positions=full_positions)
    
    create_side_view(sampled_positions,
                    f"{config.VISUALIZATION_DIR}/trajectory_side.png",
                    full_positions=full_positions)
    
    create_animation(sampled_positions, marker_positions,
                    f"{config.VISUALIZATION_DIR}/trajectory_animation.gif",
                    sample_rate=SAMPLE_RATE)
    
    print(f"\n[SUCCESS] All visualizations created!")
    print(f"[INFO] Output directory: {config.VISUALIZATION_DIR}")


if __name__ == '__main__':
    main()