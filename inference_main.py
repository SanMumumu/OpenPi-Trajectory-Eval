import numpy as np
import os
import ast
import json
import matplotlib.pyplot as plt
from PIL import Image
from sshtunnel import SSHTunnelForwarder
from package.src.openpi_client import websocket_client_policy as _websocket_client_policy

# ==========================================
#              核心参数配置
# ==========================================
CHUNK_SIZE = 40 
BASE_DIR = r"C:\Users\SanMu\Desktop\inference"  # 根目录
# TRAIN_FOLDERS = [f"train{i}" for i in range(10)] # 生成 train0 到 train9 的列表
TRAIN_FOLDERS = ["train7"]
# ==========================================
#           第一部分：执行推理 (重构为接收路径)
# ==========================================
def run_inference(current_root):
    print(f"\n🚀 === 开始处理目录: {current_root} | Chunk Size: {CHUNK_SIZE} ===")
    
    # 动态生成当前文件夹的路径
    gt_path = os.path.join(current_root, "GT.txt")
    image_dir = os.path.join(current_root, "images")
    infer_path = os.path.join(current_root, f"infer_chunk{CHUNK_SIZE}.txt")

    # 1. 建立 SSH 隧道
    server = SSHTunnelForwarder(
        ssh_address_or_host=("218.200.126.238", 39107),
        ssh_username="dhy",
        ssh_password="iairdhy",
        remote_bind_address=("127.0.0.1", 8009),
        local_bind_address=("127.0.0.1", 8009)
    )

    server.start()
    final_execution_sequence = [] 

    try:
        policy = _websocket_client_policy.WebsocketClientPolicy(host="localhost", port=8009)

        if not os.path.exists(gt_path):
            print(f"⚠️ 跳过：未找到 GT 文件 {gt_path}")
            return False

        with open(gt_path, 'r', encoding='utf-8') as f:
            gt_data = ast.literal_eval(f.read().strip())
        
        for idx in range(0, len(gt_data), CHUNK_SIZE):
            if idx >= len(gt_data): break
            current_gt = gt_data[idx]
            if len(current_gt) < 8: continue

            robot_state = np.array(current_gt[:8], dtype=np.float32)

            frame_name = f'frame_{idx:06d}.png' 
            img_path_cam1 = os.path.join(image_dir, 'cam1', frame_name)
            
            if not os.path.exists(img_path_cam1):
                print(f"❌ 错误: 图片不存在 {img_path_cam1}")
                break

            image1 = np.array(Image.open(img_path_cam1))
            image2 = np.array(Image.open(os.path.join(image_dir, 'cam2', frame_name)))
            image3 = np.zeros_like(image2) 

            obs_dict = {
                "observation.image1": image1,
                "observation.image2": image2,
                "observation.image3": image3,
                "state": robot_state,
                "prompt": "Pick up the pen and put it in the basket.",
            }

            result = policy.infer(obs_dict)
            actions_to_execute = result["actions"][:CHUNK_SIZE]
            final_execution_sequence.extend(actions_to_execute.tolist())

        with open(infer_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(final_execution_sequence))
        print(f"✅ 推理保存至: {infer_path}")
        return True

    finally:
        server.stop()

# ==========================================
#           第二部分：绘制对比图 (重构)
# ==========================================
def load_data_for_plot(filepath):
    if not os.path.exists(filepath): return None
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    try:
        return np.array(json.loads(content))
    except:
        try: return np.array(ast.literal_eval(content))
        except: return None

def plot_comparison(current_root):
    gt_path = os.path.join(current_root, "GT.txt")
    infer_path = os.path.join(current_root, f"infer_chunk{CHUNK_SIZE}.txt")
    plot_save_path = os.path.join(current_root, f"compare_chunk{CHUNK_SIZE}.png")

    gt_arr = load_data_for_plot(gt_path)
    pred_arr = load_data_for_plot(infer_path)

    if gt_arr is None or pred_arr is None:
        print(f"❌ 绘图失败：{current_root} 数据缺失")
        return

    fig, axes = plt.subplots(8, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f'Trajectory Comparison ({os.path.basename(current_root)} - Chunk {CHUNK_SIZE})', fontsize=16)
    labels = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7', 'Gripper']
    
    for dim in range(8):
        ax = axes[dim]
        ax.plot(gt_arr[:, dim], color='green', label='GT', linewidth=2, alpha=0.6)
        if pred_arr.ndim == 2:
            ax.plot(pred_arr[:, dim], color='red', linestyle='--', label='Pred', linewidth=1.5)
        ax.set_ylabel(labels[dim])
        ax.grid(True, linestyle=':', alpha=0.5)
        if dim == 0: ax.legend(loc='upper right')

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig(plot_save_path, dpi=300)
    plt.close() # 必须关闭，防止循环运行中内存溢出
    print(f"🎨 图表已保存: {plot_save_path}")

# ==========================================
#                主程序入口
# ==========================================
if __name__ == "__main__":
    for folder in TRAIN_FOLDERS:
        full_path = os.path.join(BASE_DIR, folder)
        
        if os.path.exists(full_path):
            # 1. 运行推理
            success = run_inference(full_path)
            
            # 2. 如果推理成功，运行绘图
            if success:
                plot_comparison(full_path)
        else:
            print(f"跳过：文件夹 {full_path} 不存在")

    print("\n✨ 所有文件夹处理完毕！")