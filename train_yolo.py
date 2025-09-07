# train_yolo.py
# 说明：使用 ultralytics 的 YOLOv8，自动下载并训练 COCO128（经典教学小数据集）
from ultralytics import YOLO

def main():
    # 你也可以改成 'yolov8n.pt'/'yolov8s.pt' 等不同规模的初始权重
    model = YOLO('yolov8n.pt')  # nano 版，训练更快

    # 1) 训练：数据集使用内置的 coco128.yaml（会自动下载）
    model.train(
        data='coco128.yaml',
        epochs=20,
        imgsz=640,
        batch=16,
        device=0,            # GPU:0；若无GPU可改为 'cpu'
        workers=4,
        project='runs_train', 
        name='yolov8n_coco128',
        verbose=True
    )

    # 2) 验证：对最佳权重进行验证
    model.val(
        data='coco128.yaml',
        device=0,
        project='runs_val',
        name='yolov8n_coco128_val'
    )

    # 3) 推理：用几张内置的示例图像做预测
    results = model.predict(
        source='https://ultralytics.com/images/bus.jpg',
        conf=0.25,
        device=0,
        project='runs_predict',
        name='demo_bus'
    )
    print("预测完成，输出目录：runs_predict/demo_bus")

if __name__ == "__main__":
    main()
