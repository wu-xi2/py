
# utils.py — 工具箱
# 使用框架: OpenCV (cv2) + NumPy (np) + Pillow (PIL)
# 作用: 提供 4 个基础工具函数，被其他所有模块调用

import cv2                # OpenCV: 计算机视觉库，用来画框、写文字、颜色转换
import numpy as np        # NumPy: 科学计算库，处理数组和矩阵运算
from PIL import Image     # Pillow: 图片处理库，用来缩放和格式转换


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # 计算两个向量的余弦相似度，返回 0~1 之间的值
    # 向量方向完全一致 = 1.0，互相垂直 = 0.0，完全相反 = -1.0
    a = np.asarray(a)      # 把 a 转成 NumPy 数组（如果是列表的话就自动转换）
    a = a.flatten()        # flatten() 把多维数组压扁成一维（512个数字排成一行）
    b = np.asarray(b)      # 同样处理 b
    b = b.flatten()
    norm_a = np.linalg.norm(a)  # 计算向量 a 的"长度"（勾股定理在 N 维的推广）
    norm_b = np.linalg.norm(b)  # 计算向量 b 的"长度"
    if norm_a == 0 or norm_b == 0:  # 如果有任何一个向量长度为 0（全是 0）
        return 0.0                   # 没法比，直接返回 0
    # 余弦相似度公式: cos(θ) = (A·B) / (|A|×|B|)
    # np.dot(a, b) = 点积（对应位置相乘再求和）
    # 除以 norm_a * norm_b 把结果缩放到 [-1, 1] 之间
    return float(np.dot(a, b) / (norm_a * norm_b))


def preprocess_face(face_img: np.ndarray, target_size: tuple = (160, 160)) -> Image.Image:
    # 人脸预处理：把人脸图片统一成模型能接受的格式
    # 输入可以是 NumPy 数组（OpenCV 格式）或 PIL Image
    # 输出: 160×160 的 RGB 图像（PIL Image 格式）
    if isinstance(face_img, np.ndarray):    # 判断：如果输入是 NumPy 数组（OpenCV 读出来的）
        if face_img.ndim == 3 and face_img.shape[2] == 3:  # 如果是 3 通道的彩色图
            # OpenCV 用 BGR（蓝绿红）顺序，模型需要 RGB（红绿蓝）
            # COLOR_BGR2RGB 就是做这个转换
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_img)  # 把 NumPy 数组转成 PIL Image 对象
    elif isinstance(face_img, Image.Image):   # 如果输入已经是 PIL Image
        face_pil = face_img.convert("RGB")     # 确保是 RGB 模式（有的图片是 RGBA 或灰度）
    else:                                      # 两种都不是 → 报错
        raise TypeError(f"不支持的图像类型: {type(face_img)}")
    # Image.BILINEAR = 双线性插值法，一种平滑的缩放算法
    # 把图片缩放到 target_size（默认 160×160），这是模型的输入尺寸要求
    face_pil = face_pil.resize(target_size, Image.BILINEAR)
    return face_pil         # 返回处理好的 PIL Image


def draw_face_box(
    frame: np.ndarray,        # 摄像头当前画面（函数会直接修改这个数组！）
    bbox: list,               # 人脸位置 [左上角x, 左上角y, 右下角x, 右下角y]
    name: str = "Unknown",    # 识别出的名字，默认 "Unknown"
    confidence: float = 0.0,  # 匹配相似度 (0~1)，默认 0
    landmarks: list = None,   # 5 个关键点坐标 [(x,y), (x,y), ...]，没有就是 None
) -> np.ndarray:
    # 在画面上画人脸框 + 名字标签 + 关键点
    # 认识的人 → 绿色框 + 显示名字和相似度
    # 不认识的人 → 红色框 + 显示 "Unknown"
    x1, y1, x2, y2 = [int(v) for v in bbox]  # 把坐标从浮点数转成整数（像素坐标没有小数）

    if name != "Unknown":                     # 如果识别出了名字（不是陌生人）
        color = (0, 255, 0)                   # BGR 颜色: 蓝=0, 绿=255, 红=0 → 纯绿色
        label = f"{name} ({confidence:.2f})"  # 标签文字，比如 "张三 (0.85)"
    else:                                      # 没识别出来
        color = (0, 0, 255)                   # BGR 颜色: 蓝=0, 绿=0, 红=255 → 纯红色
        label = "Unknown"                     # 标签显示 Unknown

    # 自动计算边框粗细：取画面宽高的较小值 ÷ 300，但最少 2 像素
    # 画面越大框越粗，小画面也不会太粗
    thickness = max(2, int(min(frame.shape[0], frame.shape[1]) / 300))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    # 画矩形框: (左上角坐标, 右下角坐标, 颜色, 线条粗细)

    # getTextSize() 测量文字在画面上会占多少像素
    # 返回值: (文字宽度tw, 文字高度th), 基线baseline
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

    # 在人脸框上方画一个实心矩形做文字的背景色块
    # 坐标: 左上角 (x1, y1 - th - 10), 右下角 (x1 + tw + 8, y1)
    # -1 表示填充实心（不是画轮廓）
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)

    # 在背景色块上写白色文字
    # 参数: 画面, 文字内容, 左下角坐标, 字体, 字号, 颜色(BGR), 粗细
    cv2.putText(
        frame, label, (x1 + 4, y1 - 6),            # 位置: 色块内偏右下一点
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,  # 白色, 大小0.6, 粗2
    )

    if landmarks:                         # 如果有 5 个关键点数据
        for (lx, ly) in landmarks:         # 逐个遍历每个关键点
            # 画一个青色小圆点，半径 2 像素，实心填充
            # (255, 255, 0) = B=255, G=255, R=0 → 青色
            cv2.circle(frame, (int(lx), int(ly)), 2, (255, 255, 0), -1)

    return frame          # 返回画好框的画面（其实原数组已被修改，return 为了链式调用）


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    # 在画面左上角显示当前帧率（FPS = 每秒处理多少帧）
    # FPS ≥ 25 流畅，FPS < 10 卡顿
    text = f"FPS: {fps:.1f}"              # 格式化成字符串，保留 1 位小数

    # 在坐标 (10, 30) 位置写黄色文字
    # cv2.FONT_HERSHEY_SIMPLEX = 简单字体
    # (0, 255, 255) = B=0, G=255, R=255 → 黄色
    cv2.putText(
        frame, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )
    return frame
