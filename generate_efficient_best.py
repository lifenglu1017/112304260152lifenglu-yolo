from ultralytics import YOLO
import csv
from pathlib import Path

def main():
    print("使用efficient_train(best)生成正确格式提交文件")

    model_path = 'runs/detect/runs/efficient_train/weights/best.pt'

    if not Path(model_path).exists():
        print(f"模型不存在: {model_path}")
        return

    print(f"加载模型: {model_path}")
    model = YOLO(model_path)

    test_dir = Path('test/images')
    image_files = sorted(list(test_dir.glob('*.jpg')))

    print(f"找到 {len(image_files)} 张测试图像")

    submission_file = 'sample_submission.csv'

    with open(submission_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])

        total_detections = 0

        for i, img_path in enumerate(image_files):
            if i % 20 == 0:
                print(f"处理第 {i+1}/{len(image_files)} 张图像...")

            results = model.predict(
                source=str(img_path),
                imgsz=640,
                conf=0.001,
                iou=0.5,
                augment=True,
                device='cpu',
                max_det=100
            )

            for result in results:
                boxes = result.boxes
                orig_img = result.orig_img
                img_height, img_width = orig_img.shape[:2]

                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    width = x2 - x1
                    height = y2 - y1
                    x_center = (x1 + width / 2) / img_width
                    y_center = (y1 + height / 2) / img_height
                    norm_width = width / img_width
                    norm_height = height / img_height
                    class_id = int(box.cls)
                    conf = float(box.conf)

                    if width > 5 and height > 5 and conf > 0.001:
                        writer.writerow([img_path.name, class_id, x_center, y_center, norm_width, norm_height, conf])
                        total_detections += 1

    print(f"提交文件已生成: {submission_file}")
    print(f"总检测数: {total_detections}")

if __name__ == '__main__':
    main()
