"""
評估軌跡準確度
比較估計的軌跡與ground truth的差異
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def load_trajectory(json_path):
    """載入估計的軌跡"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    positions = []
    frame_indices = []
    
    for frame in data['frames']:
        if frame.get('success', False):
            positions.append(frame['position'])
            frame_indices.append(frame['frame_idx'])
    
    return np.array(positions), np.array(frame_indices)


def load_ground_truth(json_path):
    """載入ground truth"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    positions = []
    frame_indices = []
    
    for frame_data in data:
        positions.append(frame_data['t_world'])
        frame_indices.append(frame_data['frame'])
    
    return np.array(positions), np.array(frame_indices)


def align_trajectories(est_pos, est_frames, gt_pos, gt_frames):
    """對齊兩個軌跡(根據frame index)"""
    aligned_est = []
    aligned_gt = []
    aligned_frames = []
    
    # 建立frame index到position的映射
    est_dict = {frame: pos for frame, pos in zip(est_frames, est_pos)}
    gt_dict = {frame: pos for frame, pos in zip(gt_frames, gt_pos)}
    
    # 找出共同的frame indices
    common_frames = sorted(set(est_frames) & set(gt_frames))
    
    for frame in common_frames:
        aligned_est.append(est_dict[frame])
        aligned_gt.append(gt_dict[frame])
        aligned_frames.append(frame)
    
    return np.array(aligned_est), np.array(aligned_gt), np.array(aligned_frames)


def calculate_errors(est_pos, gt_pos):
    """計算各種誤差指標"""
    # 逐點誤差
    errors = np.linalg.norm(est_pos - gt_pos, axis=1)
    
    # 統計指標
    metrics = {
        'mean_error': np.mean(errors),
        'median_error': np.median(errors),
        'std_error': np.std(errors),
        'min_error': np.min(errors),
        'max_error': np.max(errors),
        'rmse': np.sqrt(np.mean(errors**2)),
        'mae': np.mean(errors)
    }
    
    # 分軸誤差
    axis_errors = np.abs(est_pos - gt_pos)
    metrics['mean_error_x'] = np.mean(axis_errors[:, 0])
    metrics['mean_error_y'] = np.mean(axis_errors[:, 1])
    metrics['mean_error_z'] = np.mean(axis_errors[:, 2])
    
    return errors, metrics


def print_metrics(metrics, num_points):
    """打印評估指標"""
    print("\n" + "="*60)
    print("TRAJECTORY ACCURACY EVALUATION")
    print("="*60)
    print(f"\nNumber of aligned frames: {num_points}")
    print(f"\n{'Metric':<25} {'Value (meters)':<15} {'Value (cm)':<15}")
    print("-"*60)
    
    metric_names = {
        'mean_error': 'Mean Error',
        'median_error': 'Median Error',
        'std_error': 'Std Deviation',
        'min_error': 'Min Error',
        'max_error': 'Max Error',
        'rmse': 'RMSE',
        'mae': 'MAE (Mean Abs Error)'
    }
    
    for key in ['mean_error', 'median_error', 'std_error', 'min_error', 'max_error', 'rmse', 'mae']:
        name = metric_names[key]
        value_m = metrics[key]
        value_cm = value_m * 100
        print(f"{name:<25} {value_m:<15.4f} {value_cm:<15.2f}")
    
    print("\n" + "-"*60)
    print("Per-Axis Mean Absolute Error:")
    print("-"*60)
    print(f"{'X-axis':<25} {metrics['mean_error_x']:<15.4f} {metrics['mean_error_x']*100:<15.2f}")
    print(f"{'Y-axis':<25} {metrics['mean_error_y']:<15.4f} {metrics['mean_error_y']*100:<15.2f}")
    print(f"{'Z-axis':<25} {metrics['mean_error_z']:<15.4f} {metrics['mean_error_z']*100:<15.2f}")
    print("="*60 + "\n")


def plot_error_analysis(est_pos, gt_pos, errors, frames, output_dir):
    """繪製誤差分析圖表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 誤差隨時間變化
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 誤差曲線
    axes[0, 0].plot(frames, errors * 100, 'b-', linewidth=1.5, alpha=0.7)
    axes[0, 0].axhline(y=np.mean(errors) * 100, color='r', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(errors)*100:.2f} cm')
    axes[0, 0].set_xlabel('Frame Index', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Position Error (cm)', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Position Error Over Time', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=10)
    
    # 誤差分布直方圖
    axes[0, 1].hist(errors * 100, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(x=np.mean(errors) * 100, color='r', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(errors)*100:.2f} cm')
    axes[0, 1].axvline(x=np.median(errors) * 100, color='g', linestyle='--', 
                       linewidth=2, label=f'Median: {np.median(errors)*100:.2f} cm')
    axes[0, 1].set_xlabel('Position Error (cm)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Error Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 各軸誤差比較
    axis_errors = np.abs(est_pos - gt_pos) * 100
    axes[1, 0].plot(frames, axis_errors[:, 0], 'r-', linewidth=1.5, alpha=0.7, label='X-axis')
    axes[1, 0].plot(frames, axis_errors[:, 1], 'g-', linewidth=1.5, alpha=0.7, label='Y-axis')
    axes[1, 0].plot(frames, axis_errors[:, 2], 'b-', linewidth=1.5, alpha=0.7, label='Z-axis')
    axes[1, 0].set_xlabel('Frame Index', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Absolute Error (cm)', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Per-Axis Errors Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 各軸誤差箱型圖
    box_data = [axis_errors[:, 0], axis_errors[:, 1], axis_errors[:, 2]]
    bp = axes[1, 1].boxplot(box_data, labels=['X-axis', 'Y-axis', 'Z-axis'],
                            patch_artist=True, showmeans=True)
    colors = ['lightcoral', 'lightgreen', 'lightblue']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    axes[1, 1].set_ylabel('Absolute Error (cm)', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Per-Axis Error Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/error_analysis.png", dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir}/error_analysis.png")
    plt.close()
    
    # 2. 3D軌跡比較
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2],
           'g-', linewidth=3, label='Ground Truth', alpha=0.8)
    ax.plot(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2],
           'b-', linewidth=2, label='Estimated', alpha=0.7)
    
    # 起點終點
    ax.scatter(*gt_pos[0], c='green', s=300, marker='o', 
              edgecolors='black', linewidths=2, label='GT Start')
    ax.scatter(*est_pos[0], c='blue', s=300, marker='o',
              edgecolors='black', linewidths=2, label='Est Start')
    
    ax.set_xlabel('X (meters)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z (meters)', fontsize=12, fontweight='bold')
    ax.set_title('Trajectory Comparison - 3D View', fontsize=16, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.view_init(elev=20, azim=45)
    
    plt.savefig(f"{output_dir}/trajectory_comparison_3d.png", 
               dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir}/trajectory_comparison_3d.png")
    plt.close()
    
    # 3. 俯視圖比較
    fig, ax = plt.subplots(figsize=(12, 12))
    
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], 'g-', linewidth=3, 
           label='Ground Truth', alpha=0.8)
    ax.plot(est_pos[:, 0], est_pos[:, 1], 'b-', linewidth=2,
           label='Estimated', alpha=0.7)
    
    ax.scatter(gt_pos[0, 0], gt_pos[0, 1], c='green', s=300, marker='o',
              edgecolors='black', linewidths=2, label='GT Start', zorder=5)
    ax.scatter(est_pos[0, 0], est_pos[0, 1], c='blue', s=300, marker='o',
              edgecolors='black', linewidths=2, label='Est Start', zorder=5)
    
    ax.set_xlabel('X (meters)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y (meters)', fontsize=13, fontweight='bold')
    ax.set_title('Trajectory Comparison - Top View', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axis('equal')
    ax.legend(fontsize=11)
    
    plt.savefig(f"{output_dir}/trajectory_comparison_top.png",
               dpi=config.VISUALIZATION_DPI, bbox_inches='tight')
    print(f"[OK] Saved: {output_dir}/trajectory_comparison_top.png")
    plt.close()


def save_detailed_report(metrics, errors, frames, output_path):
    """儲存詳細報告"""
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TRAJECTORY ACCURACY EVALUATION - DETAILED REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Number of aligned frames: {len(frames)}\n\n")
        
        f.write("Overall Metrics:\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean Error:        {metrics['mean_error']:.4f} m ({metrics['mean_error']*100:.2f} cm)\n")
        f.write(f"Median Error:      {metrics['median_error']:.4f} m ({metrics['median_error']*100:.2f} cm)\n")
        f.write(f"Std Deviation:     {metrics['std_error']:.4f} m ({metrics['std_error']*100:.2f} cm)\n")
        f.write(f"Min Error:         {metrics['min_error']:.4f} m ({metrics['min_error']*100:.2f} cm)\n")
        f.write(f"Max Error:         {metrics['max_error']:.4f} m ({metrics['max_error']*100:.2f} cm)\n")
        f.write(f"RMSE:              {metrics['rmse']:.4f} m ({metrics['rmse']*100:.2f} cm)\n")
        f.write(f"MAE:               {metrics['mae']:.4f} m ({metrics['mae']*100:.2f} cm)\n\n")
        
        f.write("Per-Axis Mean Absolute Error:\n")
        f.write("-"*80 + "\n")
        f.write(f"X-axis:            {metrics['mean_error_x']:.4f} m ({metrics['mean_error_x']*100:.2f} cm)\n")
        f.write(f"Y-axis:            {metrics['mean_error_y']:.4f} m ({metrics['mean_error_y']*100:.2f} cm)\n")
        f.write(f"Z-axis:            {metrics['mean_error_z']:.4f} m ({metrics['mean_error_z']*100:.2f} cm)\n\n")
        
        f.write("Error Percentiles:\n")
        f.write("-"*80 + "\n")
        percentiles = [50, 75, 90, 95, 99]
        for p in percentiles:
            val = np.percentile(errors, p)
            f.write(f"{p}th percentile:    {val:.4f} m ({val*100:.2f} cm)\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"[OK] Saved: {output_path}")


def main():
    # 檔案路徑
    trajectory_path = f"{config.OUTPUT_DIR}/trajectory.json"
    gt_path = f"{config.DATA_DIR}/camera_gt.json"
    
    # 檢查檔案是否存在
    if not os.path.exists(trajectory_path):
        print(f"[ERROR] Trajectory file not found: {trajectory_path}")
        sys.exit(1)
    
    if not os.path.exists(gt_path):
        print(f"[ERROR] Ground truth file not found: {gt_path}")
        print(f"[INFO] Please place camera_gt.json in {config.OUTPUT_DIR}/")
        sys.exit(1)
    
    print(f"[INFO] Loading estimated trajectory: {trajectory_path}")
    est_pos, est_frames = load_trajectory(trajectory_path)
    print(f"[INFO] Loaded {len(est_pos)} estimated positions")
    
    print(f"[INFO] Loading ground truth: {gt_path}")
    gt_pos, gt_frames = load_ground_truth(gt_path)
    print(f"[INFO] Loaded {len(gt_pos)} ground truth positions")
    
    # 對齊軌跡
    print(f"[INFO] Aligning trajectories...")
    est_aligned, gt_aligned, aligned_frames = align_trajectories(
        est_pos, est_frames, gt_pos, gt_frames
    )
    
    if len(est_aligned) == 0:
        print("[ERROR] No common frames found between trajectories!")
        sys.exit(1)
    
    print(f"[INFO] Aligned {len(est_aligned)} frames")
    
    # 計算誤差
    print(f"[INFO] Calculating errors...")
    errors, metrics = calculate_errors(est_aligned, gt_aligned)
    
    # 打印結果
    print_metrics(metrics, len(est_aligned))
    
    # 生成視覺化
    output_dir = f"{config.VISUALIZATION_DIR}/accuracy"
    print(f"\n[INFO] Generating visualizations...")
    plot_error_analysis(est_aligned, gt_aligned, errors, aligned_frames, output_dir)
    
    # 儲存詳細報告
    report_path = f"{output_dir}/accuracy_report.txt"
    save_detailed_report(metrics, errors, aligned_frames, report_path)
    
    print(f"\n[SUCCESS] Accuracy evaluation completed!")
    print(f"[INFO] Results saved to: {output_dir}")


if __name__ == '__main__':
    main()