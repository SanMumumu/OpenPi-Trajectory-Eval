import numpy as np
import os
import json
import ast
import csv

# ==========================================
#              参数配置
# ==========================================
CHUNK_SIZE = 40
BASE_DIR = r"C:\Users\SanMu\Desktop\inference"
TRAIN_FOLDERS = [f"train{i}" for i in range(10)]
CSV_SAVE_PATH = os.path.join(BASE_DIR, f"separate_evaluation_chunk{CHUNK_SIZE}.csv") # 改了下文件名以作区分

# ==========================================
#              数据工具函数
# ==========================================
def load_data(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    try:
        return np.array(json.loads(content))
    except:
        try:
            return np.array(ast.literal_eval(content))
        except:
            return None

def calculate_metrics(gt, pred):
    length = min(len(gt), len(pred))
    if length == 0: 
        return None, None
    
    gt_sync = gt[:length]
    pred_sync = pred[:length]
    
    # 将 8 维数据拆分：前 7 维是关节，第 8 维是夹爪
    gt_joints, pred_joints = gt_sync[:, :7], pred_sync[:, :7]
    gt_gripper, pred_gripper = gt_sync[:, 7], pred_sync[:, 7]
    
    # 分别计算 MSE
    joints_mse = np.mean((gt_joints - pred_joints)**2)
    gripper_mse = np.mean((gt_gripper - pred_gripper)**2)
    
    return joints_mse, gripper_mse

# ==========================================
#                执行任务
# ==========================================
def main():
    results_for_csv = []
    # 更新表头：分别展示关节和夹爪的数据
    headers = [
        "Folder", 
        "Base_Joints_MSE", "Novel_Joints_MSE", "Joints_Impr_%", "Joints_Winner",
        "Base_Gripper_MSE", "Novel_Gripper_MSE", "Gripper_Impr_%", "Gripper_Winner"
    ]

    print(f"📊 开始处理并在以下路径生成 CSV: {CSV_SAVE_PATH}\n")

    for folder in TRAIN_FOLDERS:
        path = os.path.join(BASE_DIR, folder)
        if not os.path.exists(path):
            continue

        gt = load_data(os.path.join(path, "GT.txt"))
        base_pred = load_data(os.path.join(path, f"infer_chunk{CHUNK_SIZE}.txt"))
        novel_pred = load_data(os.path.join(path, f"novelinfer_chunk{CHUNK_SIZE}.txt"))

        if gt is not None and base_pred is not None and novel_pred is not None:
            # 获取关节和夹爪的 MSE
            base_joints, base_gripper = calculate_metrics(gt, base_pred)
            novel_joints, novel_gripper = calculate_metrics(gt, novel_pred)

            if base_joints is not None:
                # --- 1. 计算关节 (Joints) 数据 ---
                j_improvement = 0.0 if base_joints == 0 else (base_joints - novel_joints) / base_joints * 100
                j_winner = "NOVEL" if novel_joints < base_joints else "BASE"

                # --- 2. 计算夹爪 (Gripper) 数据 ---
                g_improvement = 0.0 if base_gripper == 0 else (base_gripper - novel_gripper) / base_gripper * 100
                g_winner = "NOVEL" if novel_gripper < base_gripper else "BASE"

                # 整合入当前行
                row = [
                    folder, 
                    f"{base_joints:.8f}", f"{novel_joints:.8f}", f"{j_improvement:.2f}%", j_winner,
                    f"{base_gripper:.8f}", f"{novel_gripper:.8f}", f"{g_improvement:.2f}%", g_winner
                ]
                results_for_csv.append(row)
                print(f"✅ 已处理 {folder} | 关节胜出: {j_winner} | 夹爪胜出: {g_winner}")
            else:
                print(f"⚠️ 跳过 {folder}: 提取的数据为空数组")
        else:
            print(f"⚠️ 跳过 {folder}: 文件不全或解析失败")

    # 写入 CSV
    with open(CSV_SAVE_PATH, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(results_for_csv)

    print(f"\n✨ 所有数据已写入 CSV 文件！")
    print(f"文件位置: {CSV_SAVE_PATH}")

if __name__ == "__main__":
    main()