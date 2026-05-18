from ultralytics import YOLO
from pathlib import Path
import csv
from datetime import datetime

log_file = open(f'efficient_training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt', 'w')

def log(message):
    print(message)
    log_file.write(message + '\n')
    log_file.flush()

try:
    log("=" * 70)
    log("Efficient YOLOv8 Training (50 epochs)")
    log("=" * 70)
    
    log("\n【优化训练策略】")
    log("1. 使用 yolov8n.pt (nano模型，训练最快)")
    log("2. 图像尺寸: 416 (适中，平衡速度和精度)")
    log("3. Batch size: 16 (使用较大batch提高效率)")
    log("4. Epochs: 50")
    log("5. 启用早停: patience=20")
    log("6. 数据增强: mosaic, mixup, copy_paste")
    
    log("\n1. Loading model...")
    model = YOLO('yolov8n.pt')
    log("   Model: yolov8n.pt")
    
    log("\n2. Starting training...")
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=416,        # 适中的图像尺寸
        batch=16,         # 较大的batch
        device='cpu',
        project='runs',
        name='efficient_train',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=10,
        patience=20,      # 早停策略
        cos_lr=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
    )
    
    log("\n3. Training completed!")
    
    log("\n4. Loading best model...")
    model_path = 'runs/efficient_train/weights/best.pt'
    if not Path(model_path).exists():
        model_path = 'runs/efficient_train/weights/last.pt'
    
    log(f"   Model: {model_path}")
    model = YOLO(model_path)
    
    log("\n5. Generating submission...")
    image_paths = sorted([p for p in Path('test/images').iterdir() if p.is_file()])
    log(f"   Test images: {len(image_paths)}")
    
    count = 0
    with open('submission.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])
        
        for i, img_path in enumerate(image_paths):
            results = model.predict(source=str(img_path), conf=0.001, save=False, verbose=False)
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        x_center, y_center, width, height = box.xywhn[0].tolist()
                        writer.writerow([
                            img_path.name,
                            int(box.cls[0].item()),
                            x_center,
                            y_center,
                            width,
                            height,
                            float(box.conf[0].item())
                        ])
                        count += 1
            
            if (i + 1) % 100 == 0:
                log(f"   Processed {i + 1}/{len(image_paths)} (detections: {count})")
    
    log(f"\n6. Done! Detections: {count}")
    log("=" * 70)
    
except Exception as e:
    log(f"\nERROR: {e}")
    import traceback
    log(traceback.format_exc())
finally:
    log_file.close()
