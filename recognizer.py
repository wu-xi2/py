
# recognizer.py — 人脸特征提取器
# 使用框架: facenet-pytorch (InceptionResnetV1) + PyTorch (torch)
# 作用: 把人脸图片变成 512 个数字的特征向量（数学指纹）
# 原理: InceptionResnetV1 深度神经网络（预训练在 331 万张人脸上）

import numpy as np                     # NumPy: 数组运算
import torch                           # PyTorch: 深度学习框架
from facenet_pytorch import InceptionResnetV1  # 人脸识别模型（预训练好的）
from utils import preprocess_face      # 从工具箱导入图片预处理函数


class FaceRecognizer:
    # InceptionResnetV1 人脸特征提取器
    # 封装模型的加载和推理，输入人脸输出 512 个数字

    def __init__(self, device: str = "cpu"):
        # 初始化: 加载已经训练好的模型
        # device: "cpu" 或 "cuda"（有 NVIDIA 显卡就用 cuda）
        self.device = device          # 记住用哪个设备

        try:                          # 尝试加载模型
            # InceptionResnetV1 = 深度卷积神经网络
            # pretrained="vggface2": 使用在 VGGFace2 数据集上预训练的权重
            #   VGGFace2 包含 331 万张人脸、9131 个人
            # classify=False: 输出 512 维特征向量，不做分类
            self.model = InceptionResnetV1(
                pretrained="vggface2",  # 使用 VGGFace2 预训练权重
                classify=False,         # False=输出特征向量，True=输出人名编号
                device=device,          # 在哪个设备上运行
            )
            self.model.eval()                # eval() = 切换到"评估模式"
            # 模型有两种模式:
            #   训练模式（train）: 会更新参数，计算梯度
            #   评估模式（eval）: 参数固定，只做推理
            print(f"[FaceRecognizer] InceptionResnetV1 加载成功 (device={device})")
        except Exception as e:         # 如果加载出错
            print(f"[FaceRecognizer] 模型加载失败: {e}")  # 打印错误
            raise                      # 继续往上抛错误

    def extract(self, face_img, return_numpy: bool = True) -> np.ndarray:
        # ⭐ 核心方法: 提取人脸特征向量
        # 输入 face_img: 裁剪好的人脸图片（NumPy 数组 或 PIL Image）
        # 返回: 512 个浮点数组成的特征向量
        # 处理流程: 预处理 → 转 tensor → 模型推理 → 转回 NumPy
        if face_img is None:      # 如果没传图片
            return None            # 返回 None

        try:                      # 尝试提取特征
            # 第1步: 预处理
            # preprocess_face() 来自 utils.py
            # 把图片转成 PIL Image，缩放到 160×160
            face_pil = preprocess_face(face_img, target_size=(160, 160))

            # 第2步: 把 PIL Image 转成 PyTorch 认识的格式（张量 tensor）
            # torch.from_numpy() = NumPy 数组 → PyTorch 张量
            # .float() = 转成浮点数（默认是整数）
            # .permute(2, 0, 1) = 重排维度: (高H,宽W,通道C) → (通道C,高H,宽W)
            #   PyTorch 模型要求通道在前
            # .unsqueeze(0) = 在第0维加一个"批次"维度: (3,160,160) → (1,3,160,160)
            #   模型希望输入是一批图片，就算只有一张也要假装是"一批"
            # / 255.0 = 像素值从 0~255 归一化到 0.0~1.0
            face_tensor = (
                torch.from_numpy(np.array(face_pil))
                .float()
                .permute(2, 0, 1)   # HWC(高宽通道) → CHW(通道高宽)
                .unsqueeze(0)       # 加批次维度 (1, 3, 160, 160)
                / 255.0             # 归一化到 [0, 1]
            )

            # 第3步: 标准化到 [-1, 1]
            # 公式: (x - 0.5) / 0.5
            # 模型训练时数据范围是 [-1, 1]，所以要跟训练时保持一致
            face_tensor = (face_tensor - 0.5) / 0.5

            # 第4步: 把数据搬到指定设备上（CPU 或 GPU）
            face_tensor = face_tensor.to(self.device)

            # 第5步: 模型推理
            # torch.no_grad() = 不计算梯度（推理时不需要，省内存、加速）
            with torch.no_grad():
                embedding = self.model(face_tensor)  # 模型输出 512 个数字

            # 第6步: 转成 NumPy 数组（方便后续计算余弦相似度）
            if return_numpy:
                # .cpu() = 从 GPU 搬回 CPU（如果之前在 GPU 上的话）
                # .numpy() = PyTorch 张量 → NumPy 数组
                # .flatten() = 压扁成一维数组 (1,512) → (512,)
                embedding = embedding.cpu().numpy().flatten()

            return embedding      # 返回 512 个数字

        except Exception as e:    # 如果特征提取出错
            print(f"[FaceRecognizer] 特征提取出错: {e}")
            return None           # 返回 None，不崩溃
