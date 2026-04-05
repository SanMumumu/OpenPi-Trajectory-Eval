import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator  # 新增：用于控制坐标轴刻度间隔
import os
import json
import ast

# ==========================================
#              参数配置
# ==========================================
CHUNK_SIZE = 40
BASE_DIR = r"C:\Users\SanMu\Desktop\inference"
TARGET_FOLDER = "train9"  # 你可以在这里修改想要可视化的文件夹，比如 train1, train2...

# ==========================================
#              数据工具函数
# ==========================================
def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"❌ 找不到文件: {filepath}")
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    try:
        return np.array(json.loads(content))
    except:
        try:
            return np.array(ast.literal_eval(content))
        except:
            print(f"❌ 文件解析失败: {filepath}")
            return None

# ==========================================
#                绘图主函数
# ==========================================
def plot_trajectories():
    folder_path = os.path.join(BASE_DIR, TARGET_FOLDER)
    
    # 1. 加载数据
    gt = load_data(os.path.join(folder_path, "GT.txt"))
    base = load_data(os.path.join(folder_path, f"infer_chunk{CHUNK_SIZE}.txt"))
    novel = load_data(os.path.join(folder_path, f"novelinfer_chunk{CHUNK_SIZE}.txt"))
    
    if gt is None or base is None or novel is None:
        print("⚠️ 数据不完整，无法绘图。请检查路径和文件。")
        return

    # 2. 准备画板 (4行2列的网格，放8个图)
    fig, axes = plt.subplots(4, 2, figsize=(16, 12))
    fig.suptitle(f"Trajectory Comparison: {TARGET_FOLDER} (Y-ticks: 0.1)", fontsize=16, fontweight='bold')
    axes = axes.flatten()

    # 3. 遍历 8 个维度进行绘制
    dimension_names = [f"Joint {i+1}" for i in range(7)] + ["Gripper"]
    
    for i in range(8):
        ax = axes[i]
        
        # 绘制三条曲线
        ax.plot(gt[:, i], label='GT (Ground Truth)', color='black', linewidth=2.5)
        ax.plot(base[:, i], label='Base Pred', color='red', linestyle='--', linewidth=1.5)
        ax.plot(novel[:, i], label='Novel Pred', color='blue', linestyle='-.', linewidth=1.5)
        
        # ==========================================
        # 修复：自适应范围 + 0.1 刻度间距
        # ==========================================
        # 1. 计算当前维度的真实最值，并增加一点留白 (10%)，防止曲线贴边
        data_min = min(np.min(gt[:, i]), np.min(base[:, i]), np.min(novel[:, i]))
        data_max = max(np.max(gt[:, i]), np.max(base[:, i]), np.max(novel[:, i]))
        margin = max((data_max - data_min) * 0.1, 0.05) 
        ax.set_ylim(data_min - margin, data_max + margin)
        
        # 2. 强制 Y 轴的主刻度间距为 0.1
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        # ==========================================
        
        # 设置标题和标签
        ax.set_title(dimension_names[i], fontsize=12)
        ax.set_xlabel("Time Steps")
        ax.set_ylabel("Value")
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(loc='best')

    # 调整布局并显示
    plt.tight_layout()
    plt.subplots_adjust(top=0.93) 
    print(f"✅ 正在展示 {TARGET_FOLDER} 的轨迹对比图...")
    plt.show()

if __name__ == "__main__":
    plot_trajectories()