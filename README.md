# 乳腺超声结节定位与良恶性分类

项目将 YOLO26n 与 ConvNeXt-Tiny 放进同一个 PyTorch 网络。输入一张乳腺超声影像，命令会输出带框的原尺寸 PNG，以及包含良恶性判断、恶性概率、定位置信度和原图坐标的 JSON。当前模型每张图处理置信度最高的一个结节。检测置信度低于 0.25 时输出「未检出结节」。

## 直接运行

在项目根目录打开 PowerShell 并安装依赖。已验证环境为 Python 3.9、PyTorch 2.8、TorchVision 0.23、Ultralytics 8.4.216，支持 CPU 和 CUDA。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

如果使用 CUDA 12.9 版 PyTorch，在安装 requirements.txt 之前用下列命令安装 GPU 版本。

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
~~~

~~~powershell
$data = 'E:\data\isicdm2026_US_datasetA_train\datasetA_train'
.\.venv\Scripts\python.exe .\predict.py --source "$data\images\benign (1).Jpg" --output 'E:\data\breast_us_e2e_prediction'
~~~

默认使用统一权重 weights/breast_ultrasound_e2e.pt，并自动选择 CUDA 或 CPU。也可显式指定 --device cpu 或 --device cuda:0。输入目录时批量处理其中的图片。预测目录需要是新目录，包含 overlays/ 和 predictions.json。

图上使用 benign（良性）、malignant（恶性）或 No lesion detected（未检出结节）。恶性概率达到 0.50 时输出 malignant。未检出时 JSON 的 lesion 为 null。

## 网络结构与联合训练

1. 整图等比例缩放并补边至 512 × 512，YOLO26n 预测结节框和置信度。
2. 网络选择最高置信度的候选框，将框四周各扩展 20%，用 PyTorch 的 grid_sample 双线性采样得到 224 × 224 的 ROI。训练与推理使用同一路径。
3. ConvNeXt-Tiny 输出良恶性 logits。联合训练同时最小化 YOLO 检测损失和交叉熵分类损失。预测框与真值的 IoU 达到 0.50 才计入分类损失。分类梯度经过 ROI 采样坐标回传到 YOLO 的边框回归头和主干。候选框的置信度排序使用离散的 argmax。
4. 推理时将预测框变换回原图坐标，在原尺寸图像上渲染边框和判断。图像渲染在网络前向计算完成后执行。

沿用图像级清单，共 637 张，训练 509 张、验证 64 张、测试 64 张。定位分支从通用 YOLO26n 权重开始训练 20 轮，分类分支复用 mu 的 ConvNeXt-Tiny。随后联合微调 5 轮，按验证集的端到端正确率和定位召回率选择权重，同分时保留最早一轮。results/gradient_check.txt 记录仅分类损失反传到 YOLO 第一层权重的梯度范数。

## 原数据路径与复现

训练与评估通过 --data 引用原有 datasetA_train 目录，影像和 YOLO 标注保留在原位置。项目和 ZIP 只含代码、模型权重、文件名清单和数值结果。YOLO 初始化训练会生成路径清单，并可能在源数据目录更新 Ultralytics 的 labels.cache。推理只需要原图。

~~~powershell
$data = 'E:\data\isicdm2026_US_datasetA_train\datasetA_train'
$convnext = 'C:\Users\46686\Documents\Codex\2026-11-23\mu\outputs\convnext_tiny_breast_us\convnext_tiny_best.pth'
$python = '.\.venv\Scripts\python.exe'

& $python .\train_detector.py --data $data --device 0 --output .\runs\yolo_init
& $python .\train_joint.py --data $data --device cuda:0 --detector-init .\runs\yolo_init\detector\weights\best.pt --classifier-init $convnext --output .\runs\joint
& $python .\evaluate.py --data $data --device cuda:0 --weights .\runs\joint\breast_ultrasound_e2e.pt --output .\runs\test
~~~

## 测试结果

[完整指标](results/test/metrics.json) · [逐图预测](results/test/test_predictions.csv) · [联合训练记录](results/joint_training.csv)

| 指标 | 结果 |
| --- | ---: |
| 正确定位（IoU ≥ 0.50） | 62/64（96.9%） |
| 端到端正确（定位和良恶性均正确） | 59/64（92.2%） |
| 正确定位样本中的分类准确率 | 59/62（95.2%） |
| 正确定位样本中的分类 ROC AUC | 0.990 |

当预测框与标注框的 IoU ≥ 0.50 且良恶性判断正确时，该图记为端到端成功。定位失败也计入总样本分母。测试集包含 50 张良性和 14 张恶性影像，采用图像级划分。数据清单没有患者 ID，因此无法验证患者级隔离，目前也没有外部测试集。

