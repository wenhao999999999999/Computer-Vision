# predict_demo.py
import os
from ultralytics import YOLO

def main():
    # 1) 训练得到的最优权重
    weight = r'runs_train/yolov8n_coco128/weights/best.pt'
    if not os.path.exists(weight):
        raise FileNotFoundError(f'未找到权重: {weight}')

    # 2) 绝对输出目录（确保一定写到当前项目下）
    abs_project = r'D:\code\AiProject\YOLO\runs_predict'
    os.makedirs(abs_project, exist_ok=True)

    # 3) 执行推理（显式指定 project/name/save）
    model = YOLO(weight)
    results = model.predict(
        source=r'https://ultralytics.com/images/zidane.jpg',
        conf=0.25,
        device=0,
        project=abs_project,      # 绝对路径，避免被全局 runs_dir 覆盖
        name='demo_zidane',       # 子目录名
        exist_ok=True,            # 已存在就覆盖
        save=True,                # 强制保存图片
        save_txt=True,            # 同时保存 YOLO 文本框
        verbose=True
    )

    # 4) 打印 YOLO 真实保存路径，并列出文件
    save_dir = results[0].save_dir if hasattr(results[0], "save_dir") else None
    print(f"\n[DEBUG] YOLO 实际保存目录: {save_dir}")
    if save_dir and os.path.isdir(save_dir):
        print("[DEBUG] 目录下的文件：")
        for fn in os.listdir(save_dir):
            print("  -", fn)
    else:
        print("[WARN] save_dir 不存在，检查 yolo settings 的 runs_dir 配置或当前工作目录。")

if __name__ == "__main__":
    main()
