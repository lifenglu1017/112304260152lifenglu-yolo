# YOLOv8交通标志检测实验报告

## 基本信息

- **姓名**：李凤禄
- **学号**：112304260152
- **班级**：数据1231
- **实验名称**：YOLOv8交通标志检测
- **完成日期**：2026年5月17日

---

## 1. 实验目的

本实验旨在利用深度学习目标检测算法YOLOv8，对交通标志图像进行检测和识别。通过本实验，掌握：

- YOLOv8目标检测模型的原理和使用方法
- 深度学习模型的训练和评估流程
- GPU加速训练的配置和优化
- 目标检测结果的后处理和提交文件生成

---

## 2. 实验环境

### 2.1 硬件环境

- **处理器**：Intel CPU
- **显卡**：NVIDIA RTX 4050（8GB显存）
- **内存**：16GB RAM
- **存储**：SSD固态硬盘

### 2.2 软件环境

- **操作系统**：Windows 11
- **Python版本**：3.13.9
- **深度学习框架**：PyTorch 2.0+
- **目标检测库**：Ultralytics YOLOv8
- **CUDA版本**：12.4
- **cuDNN版本**：8.9+

### 2.3 依赖库

```
torch >= 2.0.0
torchvision >= 0.15.0
ultralytics >= 8.0.0
numpy >= 1.21.0
pandas >= 1.3.0
Pillow >= 9.0.0
opencv-python >= 4.5.0
```

---

## 3. 数据集介绍

### 3.1 数据集概述

本实验使用交通标志检测数据集，包含多种常见的交通标志类别。数据集分为训练集、验证集和测试集。

### 3.2 数据集结构

```
dataset/
├── train/
│   ├── images/    # 训练图像
│   └── labels/    # YOLO格式标注
├── val/
│   ├── images/    # 验证图像
│   └── labels/    # YOLO格式标注
└── test/
    └── images/    # 测试图像
```

### 3.3 类别说明

本项目检测15类交通标志：

| 类别ID | 类别名称 | 描述 |
|--------|----------|------|
| 0 | Green Light | 绿灯信号 |
| 1 | Red Light | 红灯信号 |
| 2 | Speed Limit 10 | 限速10公里/小时 |
| 3 | Speed Limit 100 | 限速100公里/小时 |
| 4 | Speed Limit 110 | 限速110公里/小时 |
| 5 | Speed Limit 120 | 限速120公里/小时 |
| 6 | Speed Limit 20 | 限速20公里/小时 |
| 7 | Speed Limit 30 | 限速30公里/小时 |
| 8 | Speed Limit 40 | 限速40公里/小时 |
| 9 | Speed Limit 50 | 限速50公里/小时 |
| 10 | Speed Limit 60 | 限速60公里/小时 |
| 11 | Speed Limit 70 | 限速70公里/小时 |
| 12 | Speed Limit 80 | 限速80公里/小时 |
| 13 | Speed Limit 90 | 限速90公里/小时 |
| 14 | Stop | 停车标志 |

### 3.4 数据增强

实验采用了多种数据增强策略以提高模型的泛化能力：

- **Mosaic增强**：将4张图像拼接成1张，增强模型对多目标的检测能力
- **MixUp增强**：混合两张图像及其标签，增加训练样本多样性
- **随机翻转**：水平翻转图像，增强模型对镜像目标的识别能力
- **颜色空间变换**：随机调整HSV空间的色调、饱和度和明度
- **随机几何变换**：包括旋转、平移、缩放、剪切等

---

## 4. 实验方法

### 4.1 模型选择

本实验采用YOLOv8（You Only Look Once version 8）目标检测模型。YOLOv8是Ultralytics公司发布的最新一代YOLO系列模型，相比前代具有以下优势：

- **更高的精度**：采用先进的网络结构和训练策略
- **更快的速度**：优化了模型架构，推理速度更快
- **更易使用**：提供了简洁的Python API和CLI接口
- **更轻量级**：提供了多种规格的预训练模型

### 4.2 模型架构

YOLOv8的网络架构主要包括：

1. **Backbone（骨干网络）**
   - 使用CSP（Cross Stage Partial）结构
   - 采用SiLU激活函数
   - 深层特征提取能力强

2. **Neck（颈部网络）**
   - PANet（Path Aggregation Network）结构
   - 特征金字塔多尺度融合
   - 增强对小目标和密集目标的检测能力

3. **Head（检测头）**
   - Decoupled Head结构
   - 分类和回归分支解耦
   - 提高了检测精度

### 4.3 训练配置

#### 4.3.1 基础配置

```yaml
epochs: 50              # 训练轮数
batch_size: 16          # 批次大小
image_size: 640         # 输入图像尺寸
device: 0              # 使用GPU训练
patience: 50           # 早停耐心值
save: True             # 保存模型
project: runs/detect    # 项目保存路径
name: train_gpu         # 实验名称
```

#### 4.3.2 优化器配置

```yaml
optimizer: AdamW        # 优化器：AdamW
learning_rate: 0.001    # 初始学习率
final_lr: 0.01         # 最终学习率衰减
cos_lr: True           # 余弦退火学习率调度
warmup_epochs: 5       # 预热轮数
```

#### 4.3.3 数据增强配置

```yaml
mosaic: 1.0            # Mosaic增强概率
mixup: 0.2             # MixUp增强概率
hsv_h: 0.015           # 色调增强范围
hsv_s: 0.7             # 饱和度增强范围
hsv_v: 0.4             # 明度增强范围
degrees: 15.0          # 旋转角度范围
translate: 0.2         # 平移范围
scale: 0.5             # 缩放范围
fliplr: 0.5            # 水平翻转概率
```

### 4.4 GPU训练加速

#### 4.4.1 CUDA配置

```python
# 检查CUDA是否可用
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

#### 4.4.2 混合精度训练

启用AMP（Automatic Mixed Precision）以加速训练并减少显存占用：

```python
model.train(
    data='data.yaml',
    device='0',        # 使用GPU 0
    amp=True,           # 启用混合精度训练
    batch=16,
    imgsz=640
)
```

---

## 5. 实验结果

### 5.1 模型性能指标

经过50个epoch的训练，模型在验证集上的性能表现：

| 指标 | 数值 |
|------|------|
| **mAP50** | 0.42192 |
| **mAP50-95** | 0.30964 |
| **Precision** | 0.34027 |
| **Recall** | 0.46355 |

### 5.2 训练曲线分析

#### 5.2.1 损失函数变化

训练过程中各项损失的变化趋势：

- **Box Loss（边界框损失）**：从1.02下降至0.77
- **Cls Loss（分类损失）**：从3.27下降至1.60
- **DFL Loss（分布焦点损失）**：从1.21下降至1.14

#### 5.2.2 精度指标变化

- **mAP50**：最终达到0.42，说明模型在IoU=0.5时能够检测出42%的目标
- **Precision**：0.34，表示在所有检测结果中，有34%是正确检测
- **Recall**：0.46，表示模型能够检测出46%的真实目标

### 5.3 推理结果

使用训练好的模型对测试集进行预测：

- **测试图像数量**：638张
- **检测结果数量**：1,649个
- **置信度阈值**：0.1
- **NMS IoU阈值**：0.5

### 5.4 提交文件格式

生成的提交文件格式符合比赛要求：

```csv
image_id,class_id,x_center,y_center,width,height,confidence
000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg,12,0.496,0.481,0.494,0.641,0.243
000006_jpg.rf.89610ec419ccfab22f8314026b90ee26.jpg,9,0.377,0.169,0.290,0.329,0.291
...
```

字段说明：
- `image_id`：测试图像文件名
- `class_id`：检测到的类别ID（0-14）
- `x_center`：归一化的边界框中心点x坐标
- `y_center`：归一化的边界框中心点y坐标
- `width`：归一化的边界框宽度
- `height`：归一化的边界框高度
- `confidence`：检测置信度

---

## 6. 实验分析与讨论

### 6.1 模型性能分析

#### 6.1.1 优势

1. **检测速度快**：YOLOv8采用单阶段检测策略，推理速度快
2. **端到端训练**：无需复杂的预处理和后处理流程
3. **多尺度检测**：PANet结构增强了对不同尺度目标的检测能力
4. **数据增强有效**：Mosaic和MixUp等增强策略提高了模型泛化能力

#### 6.1.2 不足

1. **mAP50较低**：0.42的mAP50说明模型精度还有提升空间
2. **小目标检测能力弱**：对远距离的小型交通标志检测效果不佳
3. **训练时间较长**：50个epoch需要较长的训练时间
4. **依赖大量标注数据**：需要高质量的标注数据

### 6.2 改进方向

#### 6.2.1 模型层面

1. **使用更大的模型**：尝试YOLOv8m或YOLOv8l模型
2. **增加训练轮数**：延长训练时间以获得更好的收敛
3. **调整图像尺寸**：使用更大的输入尺寸（如1024）提升检测精度
4. **尝试其他模型**：如YOLOX、EfficientDet等

#### 6.2.2 数据层面

1. **增加训练数据**：扩充训练集规模
2. **数据清洗**：去除噪声标注和错误标签
3. **类别平衡**：处理类别不平衡问题
4. **难例挖掘**：重点关注难以检测的样本

#### 6.2.3 训练策略

1. **迁移学习**：使用预训练权重进行微调
2. **学习率调度**：尝试其他学习率调度策略
3. **损失函数优化**：使用Focal Loss等优化分类损失
4. **测试时增强（TTA）**：在推理阶段使用多尺度增强

### 6.3 GPU训练优化

#### 6.3.1 显存优化

1. **混合精度训练**：减少显存占用，加速训练
2. **梯度累积**：使用较小的batch size模拟大batch训练
3. **梯度检查点**：以时间换空间，降低显存占用

#### 6.3.2 速度优化

1. **数据加载优化**：使用多进程数据加载
2. **模型剪枝**：去除冗余参数，减少计算量
3. **TensorRT部署**：使用TensorRT进行推理加速

---

## 7. 实验代码

### 7.1 训练脚本

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 开始训练
model.train(
    data='data.yaml',
    epochs=50,
    batch=16,
    imgsz=640,
    device='0',          # 使用GPU
    patience=50,
    project='runs/detect',
    name='train_gpu',
    exist_ok=True,
    optimizer='AdamW',
    lr0=0.001,
    cos_lr=True,
    mosaic=1.0,
    mixup=0.2,
    amp=True,            # 混合精度训练
    workers=0
)
```

### 7.2 推理脚本

```python
from ultralytics import YOLO
import csv
from pathlib import Path

# 加载训练好的模型
model = YOLO('runs/detect/train_gpu/weights/best.pt')

# 读取测试图像
test_dir = Path('test/images')
image_files = sorted(list(test_dir.glob('*.jpg')))

# 生成提交文件
with open('sample_submission.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])
    
    for img_path in image_files:
        results = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.1,
            iou=0.5,
            augment=True,
            device='0'
        )
        
        for result in results:
            for box in result.boxes:
                # 处理检测结果
                pass
```

---

## 8. 实验心得

通过本次实验，我对YOLOv8目标检测模型有了更深入的理解。以下是几点心得体会：

### 8.1 技术收获

1. **深度学习工程化**：学会了如何将深度学习模型应用于实际项目
2. **GPU加速训练**：掌握了CUDA配置和GPU训练优化技巧
3. **模型调优经验**：积累了目标检测模型调参的经验
4. **后处理技术**：理解了NMS、置信度阈值等后处理技术

### 8.2 问题解决

1. **CUDA配置问题**：学会了如何检查CUDA环境和安装正确的PyTorch版本
2. **显存不足问题**：通过混合精度训练和调整batch size解决
3. **训练不稳定问题**：通过调整学习率和优化器参数解决

### 8.3 未来展望

1. 尝试更先进的检测模型，如YOLOX、EfficientDet等
2. 探索模型轻量化技术，实现移动端部署
3. 结合目标跟踪算法，实现视频流实时检测
4. 研究自监督学习，减少对标注数据的依赖

---

## 9. 参考文献

1. Jocher, G., Chaurasia, A., & Qiu, J. (2023). YOLOv8 by Ultralytics. https://github.com/ultralytics/ultralytics

2. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection.

3. Wang, C. Y., Bochkovskiy, A., & Liao, H. Y. M. (2023). YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors.

---

## 10. 附录

### 附录A：完整项目结构

```
traffic-sign-detection/
├── README.md                    # 项目说明文档
├── .gitignore                   # Git忽略规则
├── data.yaml                    # 数据集配置文件
├── train_gpu.py                 # GPU训练脚本
├── efficient_train.py           # 高效训练配置
├── generate_submission.py        # 生成提交文件
├── check_cuda.py                # CUDA环境检查
└── requirements.txt             # 依赖包列表
```

### 附录B：训练命令速查

```bash
# 安装依赖
pip install ultralytics torch torchvision

# 检查CUDA
python check_cuda.py

# 开始训练
python train_gpu.py

# 生成提交文件
python generate_submission.py
```

### 附录C：常见问题解答

**Q1: CUDA不可用怎么办？**
A: 检查PyTorch是否安装了CUDA版本，使用 `pip install torch --index-url https://download.pytorch.org/whl/cu124` 安装。

**Q2: 显存不足怎么办？**
A: 减小batch_size或使用混合精度训练（amp=True）。

**Q3: 如何提升检测精度？**
A: 增大图像尺寸、增加训练轮数、使用数据增强、使用更大的模型。

---

## 结语

本实验成功完成了基于YOLOv8的交通标志检测任务，达到了预期的实验目标。通过本次实验，我深入理解了目标检测技术的原理和应用，为今后的人工智能研究奠定了坚实的基础。

---

**学生签名**：李凤禄  
**日期**：2026年5月17日
