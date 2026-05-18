from ultralytics import YOLO

print("开始GPU训练...")

model = YOLO('yolov8n.pt')

model.train(
    data='data.yaml',
    epochs=50,
    batch=16,
    imgsz=640,
    device='0',
    patience=50,
    project='runs/detect',
    name='train_gpu',
    exist_ok=True,
    optimizer='AdamW',
    lr0=0.001,
    mosaic=1.0,
    mixup=0.2,
    close_mosaic=10,
    amp=True,
    workers=0
)

print("训练完成！")
