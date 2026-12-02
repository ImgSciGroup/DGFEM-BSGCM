# 差异引导与条带上下文建模的航空小目标检测

《差异引导与条带上下文建模的航空小目标检测》的方法源码，基于 Ultralytics YOLO11。项目支持 AI-TOD 和 VisDrone 的水平框检测，提供模型配置、训练与验证入口、批量推理脚本和 AI-TOD 分尺度评估工具。

## 方法与源码

| 论文模块 | 实现 | 功能 |
| --- | --- | --- |
| 差异引导特征增强模块（DGFEM） | [`UFEM.py`](ultralytics/nn/Addmodules/UFEM.py) | 根据原始细节与上下文的有符号差和绝对差生成门控，选择性融合增强后的细节与上下文特征。 |
| 双向条带引导上下文建模模块（BSGCM） | [`BSGCM.py`](ultralytics/nn/Addmodules/BSGCM.py) | 聚合水平和垂直方向的长程上下文，通过全局到局部、局部到全局两条路径完成双向校准。 |

模型 YAML 沿用源码中的类名 `UFEM` 和 `C3k2_BSGA`。模型配置由 [`tasks.py`](ultralytics/nn/tasks.py) 加载。

## 安装

在仓库根目录的 Python 环境中执行以下命令。GPU 训练需安装与显卡和驱动匹配的 PyTorch 和 torchvision。

```bash
python -m pip install -e .
python -c "import ultralytics; print(ultralytics.__file__)"
```

安装后，输出路径应指向本仓库的 `ultralytics/__init__.py`。其余命令均从仓库根目录执行。

## 数据准备

| 数据集 | 配置 | 类别数 |
| --- | --- | ---: |
| [AI-TOD](https://github.com/jwwangchn/AI-TOD) | [`dataset/AITOD.yaml`](dataset/AITOD.yaml) | 8 |
| [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) | [`dataset/visdrone.yaml`](dataset/visdrone.yaml) | 10 |

从数据集发布页获取图像和标注。将标注转换为 YOLO 水平框格式，并将相应 YAML 中的 `path` 改为本机数据集根目录的绝对路径。数据目录应有以下结构：

```text
dataset-root/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每张图像和对应的标签文件使用相同的文件名主体。标签每行为 `class_id x_center y_center width height`，框坐标和尺寸归一化到 `[0, 1]`。类别从 0 编号，顺序按对应数据 YAML 的 `names` 设置。

## 模型配置

| 配置文件 | 用途 |
| --- | --- |
| [`yolo11.yaml`](ultralytics/cfg/models/11/yolo11.yaml) | YOLO11 基线 |
| [`yolo11-UFEM.yaml`](ultralytics/cfg/models/11/yolo11-UFEM.yaml) | DGFEM 单模块配置 |
| [`yolo11-BSGA.yaml`](ultralytics/cfg/models/11/yolo11-BSGA.yaml) | BSGCM 单模块配置 |
| [`yolo11-BSGA-UFEM.yaml`](ultralytics/cfg/models/11/yolo11-BSGA-UFEM.yaml) | DGFEM 与 BSGCM 联合配置 |
| [`yolo11-BSGA-UFEM-Universal.yaml`](ultralytics/cfg/models/11/yolo11-BSGA-UFEM-Universal.yaml) | 联合配置的另一种部署方式，调整了 BSGCM 接入位置和 P4 局部增强选项 |

在命令中用 `yolo11n-…` 或 `yolo11m-…` 指定模型尺度。加载器会读取同目录下不含尺度字母的 YAML。联合配置的部署位置以各自 YAML 为准。

## 训练

下面分别以 YOLO11n 和 YOLO11m 的联合配置为例。命令使用 800×800 输入、400 轮、批大小 8、随机种子 0，并从模型 YAML 初始化。

```bash
# AI-TOD
yolo detect train model=ultralytics/cfg/models/11/yolo11n-BSGA-UFEM.yaml data=dataset/AITOD.yaml imgsz=800 epochs=400 batch=8 seed=0 workers=0 device=0 pretrained=False project=runs/train name=aitod_yolo11n

# VisDrone
yolo detect train model=ultralytics/cfg/models/11/yolo11m-BSGA-UFEM.yaml data=dataset/visdrone.yaml imgsz=800 epochs=400 batch=8 seed=0 workers=0 device=0 pretrained=False project=runs/train name=visdrone_yolo11m
```

通过 `model` 选择基线、单模块或联合配置。CPU 环境下可用 `device=cpu` 进行小样本检查。训练日志和权重保存在对应的运行目录，最佳权重位于 `weights/best.pt`。源码保留了原工程的 WIoU 样本分配设置。复现特定实验时，以对应的配置、初始权重和训练记录为准。

## 验证和按尺度评估

使用相应数据集的配置与训练权重。对具有标注的测试集进行评估时，将 `split=val` 改为 `split=test`。

```bash
yolo detect val model=runs/train/aitod_yolo11n/weights/best.pt data=dataset/AITOD.yaml split=val imgsz=800 device=0 workers=0 save_json=True project=runs/val name=aitod
```

常规验证给出 mAP50 和 mAP50–95 等指标。AI-TOD 的 APvt、APt、APs、APm 使用 [`cocoapi-aitod`](cocoapi-aitod/) 计算。具备 C/C++ 编译工具后，可安装仓库内的评估器。

```bash
python -m pip install "Cython<3"
python -m pip install --no-build-isolation ./cocoapi-aitod/aitodpycocotools
```

将上一步导出的 `predictions.json` 与同一划分的 COCO 格式标注放在一起评估。先确认预测的 `image_id` 和 `category_id` 与标注一一对应。当前验证器按文件名生成图像 ID，非 COCO 数据的类别 ID 为 YOLO 类别编号加 1。ID 不一致时，先按标注映射，再运行评估。

```python
from aitodpycocotools.coco import COCO
from aitodpycocotools.cocoeval import COCOeval

annotations = COCO("path/to/aitod_val_annotations.json")
predictions = annotations.loadRes("runs/val/aitod/predictions.json")
evaluator = COCOeval(annotations, predictions, "bbox")
evaluator.evaluate()
evaluator.accumulate()
evaluator.summarize()
```

## 批量推理

[`detect.py`](detect.py) 可对单张图像或图像文件夹执行推理，保存带检测框的图像和含置信度的 YOLO 文本标签。

```bash
python detect.py --weights runs/train/aitod_yolo11n/weights/best.pt --source path/to/images --imgsz 800 --device cpu --project runs/detect --name aitod
```

本项目基于 [Ultralytics v8.3.113](https://github.com/ultralytics/ultralytics/tree/v8.3.113)，许可文本见 [`LICENSE`](LICENSE)。AI-TOD 评估工具的许可见 [`cocoapi-aitod/license.txt`](cocoapi-aitod/license.txt)。
