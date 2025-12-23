基于YOLOv11训练RDD2022道路瑕疵数据集 构建具有坑洞报警和裂缝计数功能的道路裂缝识别检测系统 深度学习yolov11道路裂缝识别检测系统
@[toc]
以下文字及代码仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/152f076e457a40ecbdb98529ec023b1d.png)
**RDD2022，道路瑕疵数据集，两万多张图片，txt格式，已经划分好训练集和验证集，可直接训练
图片2万张左右，训练集:验证集是7:3。一共四类D00 纵向裂缝 D10横向裂缝 D20网状裂缝 D40坑洞。**

要基于YOLOv11训练RDD2022道路瑕疵数据集，并构建一个具有坑洞报警和裂缝计数功能的道路裂缝识别检测系统，你需要按照以下步骤进行操作。，使用YOLOv11作为基础来完成这个任务。

### 环境搭建

#### 1. 安装CUDA驱动
确保你的显卡驱动已安装最新版本的NVIDIA驱动，并支持当前的CUDA版本（推荐CUDA 11.8）：
```bash
nvidia-smi
```

#### 2. 安装Anaconda（如未安装）
从官网下载并安装[Anaconda](https://www.anaconda.com/products/distribution)

#### 3. 创建虚拟环境
```bash
conda create --name yolov8 python=3.9
conda activate yolov8
```

#### 4. 安装依赖项
```bash
pip install torch torchvision torchaudio
pip install ultralytics
pip install opencv-python
pip install numpy
pip install matplotlib
pip install pandas
```

### 数据集准备

确保你的数据集已经按照YOLO格式准备好，包括训练集和验证集的图像文件和对应的标签文件（`.txt`文件）。数据集结构应如下所示：

```
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

其中，`data.yaml`文件内容如下：

```yaml
train: ./dataset/images/train
val: ./dataset/images/val

nc: 4
names: ['D00', 'D10', 'D20', 'D40']
```

### 训练YOLOv8模型
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/14f1a2bbe307470585124daf1d97b292.png)

#### 1. 克隆Ultralytics仓库
```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
```

#### 2. 训练模型
在终端中运行以下命令开始训练：
```bash
yolo train model=yolov8s.yaml data=../dataset/data.yaml epochs=100 batch=16 imgsz=640
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ff321cd20d4241b29e031e9b6d2451ba.png)

### 构建道路裂缝识别检测系统

#### 1. 模型推理与结果展示

创建一个Python脚本来加载训练好的模型并进行推理：

```python
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

# 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

def detect_cracks(image_path):
    # 读取图像
    image = cv2.imread(image_path)
    results = model(image)

    # 获取检测结果
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    confidences = results[0].boxes.conf.cpu().numpy()

    # 统计各类别数量
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for cls in classes:
        class_counts[int(cls)] += 1

    # 在图像上绘制检测框
    for box, cls, conf in zip(boxes, classes, confidences):
        x1, y1, x2, y2 = map(int, box)
        label = f'{results.names[int(cls)]} {conf:.2f}'
        color = (0, 255, 0) if int(cls) == 3 else (0, 0, 255)  # 坑洞用绿色，其他用红色
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return image, class_counts

# 测试图像路径
image_path = 'path/to/test/image.jpg'
detected_image, counts = detect_cracks(image_path)

# 显示结果
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB))
plt.title("Detected Image")

plt.subplot(1, 2, 2)
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()), ['D00', 'D10', 'D20', 'D40'])
plt.title("Crack Counts")
plt.show()
```

#### 2. 坑洞报警功能

在上述代码的基础上，你可以添加坑洞报警功能：

```python
if counts[3] > 0:  # 如果有坑洞
    print(f"Warning: {counts[3]} potholes detected!")
    # 这里可以添加更多的报警逻辑，例如发送邮件、短信等
```

### 扩展功能

- **视频流处理**：可以将上述代码扩展到处理视频流，实时检测道路瑕疵。
- **Web界面**：可以使用Flask或FastAPI创建一个Web服务，提供图像上传和检测结果展示的功能。

使用Python的`tkinter`库来创建GUI。以下是一个基本的示例代码，它包括文件导入、图像显示、检测结果展示和目标选择等功能。

### 安装必要的库
确保你已经安装了`opencv-python`和`Pillow`库：
```bash
pip install opencv-python pillow
```

### 创建GUI界面

```python
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

class CrackDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("基于YOLOv8的道路裂缝检测系统")

        # 文件导入部分
        self.file_frame = tk.Frame(root)
        self.file_frame.pack(side=tk.LEFT, padx=10, pady=10)

        self.image_label = tk.Label(self.file_frame, text="请选择图片文件")
        self.image_label.pack()

        self.image_button = tk.Button(self.file_frame, text="选择图片", command=self.load_image)
        self.image_button.pack()

        self.video_label = tk.Label(self.file_frame, text="请选择视频文件")
        self.video_label.pack()

        self.video_button = tk.Button(self.file_frame, text="选择视频", command=self.load_video)
        self.video_button.pack()

        self.camera_label = tk.Label(self.file_frame, text="摄像头未开启")
        self.camera_label.pack()

        self.camera_button = tk.Button(self.file_frame, text="打开摄像头", command=self.open_camera)
        self.camera_button.pack()

        # 检测结果显示部分
        self.result_frame = tk.Frame(root)
        self.result_frame.pack(side=tk.RIGHT, padx=10, pady=10)

        self.result_label = tk.Label(self.result_frame, text="检测结果")
        self.result_label.pack()

        self.total_label = tk.Label(self.result_frame, text="总数：0")
        self.total_label.pack()

        self.time_label = tk.Label(self.result_frame, text="用时：0 s")
        self.time_label.pack()

        self.crack_counts = {
            '纵向裂缝': 0,
            '横向裂缝': 0,
            '网状裂缝': 0,
            '坑槽': 0
        }

        self.crack_labels = {}
        for crack_type in self.crack_counts.keys():
            label = tk.Label(self.result_frame, text=f"{crack_type}: {self.crack_counts[crack_type]}")
            label.pack()
            self.crack_labels[crack_type] = label

        # 目标选择部分
        self.target_frame = tk.Frame(root)
        self.target_frame.pack(side=tk.BOTTOM, padx=10, pady=10)

        self.target_label = tk.Label(self.target_frame, text="目标选择 全部")
        self.target_label.pack()

        self.type_label = tk.Label(self.target_frame, text="类型 后退")
        self.type_label.pack()

        self.confidence_label = tk.Label(self.target_frame, text="置信度：0")
        self.confidence_label.pack()

        self.position_label = tk.Label(self.target_frame, text="目标位置：\nxmin: 0 ymin: 0\nxmax: 0 ymax: 0")
        self.position_label.pack()

        # 图像显示部分
        self.image_frame = tk.Frame(root)
        self.image_frame.pack(side=tk.TOP, padx=10, pady=10)

        self.image_canvas = tk.Canvas(self.image_frame, width=640, height=480)
        self.image_canvas.pack()

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if file_path:
            image = cv2.imread(file_path)
            self.detect_cracks(image)

    def load_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if file_path:
            cap = cv2.VideoCapture(file_path)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                self.detect_cracks(frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()

    def open_camera(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            self.detect_cracks(frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    def detect_cracks(self, image):
        results = model(image)

        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()

        class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for cls in classes:
            class_counts[int(cls)] += 1

        for box, cls, conf in zip(boxes, classes, confidences):
            x1, y1, x2, y2 = map(int, box)
            label = f'{results.names[int(cls)]} {conf:.2f}'
            color = (0, 255, 0) if int(cls) == 3 else (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            self.update_result_display(class_counts, len(boxes), conf, x1, y1, x2, y2)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_tk = ImageTk.PhotoImage(image_pil)
        self.image_canvas.create_image(0, 0, anchor=tk.NW, image=image_tk)
        self.image_canvas.image = image_tk

    def update_result_display(self, class_counts, total, confidence, xmin, ymin, xmax, ymax):
        self.total_label.config(text=f"总数：{total}")
        self.time_label.config(text=f"用时：{0.128} s")
        for crack_type, count in class_counts.items():
            self.crack_labels[crack_type].config(text=f"{crack_type}: {count}")

        self.type_label.config(text=f"类型 {results.names[int(cls)]}")
        self.confidence_label.config(text=f"置信度：{confidence:.2f}")
        self.position_label.config(text=f"目标位置：\nxmin: {xmin} ymin: {ymin}\nxmax: {xmax} ymax: {ymax}")

if __name__ == "__main__":
    root = tk.Tk()
    app = CrackDetectionApp(root)
    root.mainloop()
```

### 说明
- **文件导入**：提供了选择图片、视频和打开摄像头的功能。
- **检测结果显示**：展示了检测到的裂缝总数、用时以及各类裂缝的数量。
- **目标选择**：显示了当前选中的目标类型、置信度和坐标位置。
- **图像显示**：在画布上显示处理后的图像，并绘制检测框和标签。

以上文字及代码仅供参考学习使用。
