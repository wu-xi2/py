
# detector.py — 人脸检测器
# 使用框架: facenet-pytorch (MTCNN) + PyTorch (torch)
# 作用: 在一张图片中找出所有人脸的位置和关键点
# 原理: MTCNN 三级神经网络: P-Net→R-Net→O-Net 逐级精筛

from typing import List        # List[dict] 表示"列表里面每个元素是字典"
import numpy as np             # NumPy: 数组运算
import torch                   # PyTorch: 深度学习框架，运行 MTCNN 模型的底层引擎
from facenet_pytorch import MTCNN  # MTCNN 人脸检测模型（已经训练好的）


class FaceDetector:
    # MTCNN 人脸检测器
    # 封装了 MTCNN 的初始化和调用，返回结构化的检测结果

    def __init__(
        self,
        device: str = "cpu",          # 计算设备: "cpu" 或 "cuda"（GPU 加速）
        min_face_size: int = 40,      # 最小检测人脸: 小于 40 像素的脸忽略
        thresholds: list = None,      # MTCNN 三级阈值，越高越严格
        keep_all: bool = True,        # True=保留所有检测到的人脸，False=只保留最大的
    ):
        # 初始化 MTCNN 模型
        # thresholds 默认值 [0.6, 0.7, 0.8]
        # 分别对应三个网络 P-Net, R-Net, O-Net 的置信度门槛
        if thresholds is None:        # 如果没传阈值参数
            thresholds = [0.6, 0.7, 0.8]  # 用默认值

        self.device = device          # 把 device 记在对象上，方便其他地方用
        self.min_face_size = min_face_size  # 记录最小人脸尺寸

        try:                          # try = 尝试执行，如果出错就跳到 except
            # MTCNN 构造参数:
            # keep_all=True: 保留所有检测到的人脸框
            # post_process=False: 不自动标准化图片（让 recognizer 统一处理）
            self.mtcnn = MTCNN(
                keep_all=keep_all,        # 保留所有人脸
                device=device,            # 在哪个设备上运行（CPU或GPU）
                min_face_size=min_face_size,  # 最小人脸尺寸
                thresholds=thresholds,    # 三级阈值
                post_process=False,       # 不做标准化，由 recognizer 统一处理
            )
            print(f"[FaceDetector] MTCNN 初始化成功 (device={device})")
        except Exception as e:        # 如果初始化出错了
            print(f"[FaceDetector] 初始化失败: {e}")  # 打印错误信息
            raise                     # raise = 把错误继续往上抛，让调用者知道

    def detect(self, frame: np.ndarray) -> List[dict]:
        # 检测一张图片中的所有人脸
        # 输入 frame: OpenCV 读出来的 BGR 格式图像 (H, W, 3)
        # 返回: 列表，每个人脸一个字典
        if frame is None or frame.size == 0:  # 如果画面是空的
            return []                         # 返回空列表

        # frame[:, :, ::-1]  = 把第2维（颜色通道）倒序: BGR(0,1,2) → RGB(2,1,0)
        # .copy() = 复制一份，不修改原始数据
        frame_rgb = frame[:, :, ::-1].copy()  # OpenCV BGR → RGB（MTCNN 要求 RGB）

        try:                                  # 尝试检测
            # MTCNN 的 detect() 方法同时返回三个结果
            # landmarks=True 表示同时检测 5 个关键点
            result = self.mtcnn.detect(frame_rgb, landmarks=True)

            if result is None or result[0] is None:  # 如果没检测到任何人脸
                return []                            # 返回空列表

            boxes, probs, landmarks = result
            # boxes:     所有人脸的边界框 [[x1,y1,x2,y2], [x1,y1,x2,y2], ...]
            # probs:     每个框的置信度 [0.99, 0.87, ...]（0~1之间的概率）
            # landmarks: 每个框的 5 个关键点 [[(x,y)*5], [(x,y)*5], ...]

            faces = []                     # 准备一个空列表，用来装检测结果

            for i, box in enumerate(boxes):   # 遍历每个人脸框
                # box = [x1, y1, x2, y2]，它们是浮点数，要转成整数
                x1, y1, x2, y2 = box.astype(int)  # astype(int) = 转成整数类型
                h, w = frame.shape[:2]        # 获取画面的高度 h 和宽度 w

                # 边界裁剪：确保人脸框不超出图像边界
                x1 = max(0, x1)    # 如果 x1 < 0，就设为 0（不能超出左边界）
                y1 = max(0, y1)    # 如果 y1 < 0，就设为 0（不能超出上边界）
                x2 = min(w, x2)    # 如果 x2 > w，就设为 w（不能超出右边界）
                y2 = min(h, y2)    # 如果 y2 > h，就设为 h（不能超出下边界）

                if x2 <= x1 or y2 <= y1:  # 如果裁剪后框变成无效（宽或高 ≤ 0）
                    continue              # 跳过这个框，处理下一个

                # 从原图中裁剪出人脸区域
                # NumPy 切片: frame_rgb[行范围, 列范围]
                face_img = frame_rgb[y1:y2, x1:x2]  # 取出 y1~y2 行, x1~x2 列

                # 把检测结果打包成一个字典
                face_info = {
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],  # 人脸坐标（整数）
                    "confidence": float(probs[i]) if probs is not None else 1.0,
                    # 置信度: 模型有多确定这是人脸，None 就默认 1.0
                    "landmarks": (
                        [(float(lm[0]), float(lm[1])) for lm in landmarks[i]]
                        if landmarks is not None
                        else None
                    ),
                    # 5个关键点: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
                    # 每个点 (x, y) 坐标
                    "face_img": face_img,  # 裁剪出来的 RGB 人脸图像
                }
                faces.append(face_info)  # 把这个人的信息加到列表末尾

            return faces  # 返回所有人脸的信息列表

        except Exception as e:          # 如果检测过程出了任何错误
            print(f"[FaceDetector] 检测出错: {e}")  # 打印错误
            return []                   # 返回空列表，不崩溃
