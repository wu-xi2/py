
# main.py — 实时人脸识别主程序（本地单机版）
# 使用框架: OpenCV (cv2) + 本项目各模块
# 流程: 摄像头 → 找脸 → 提取特征 → 比对识别 → 画框显示
# 运行: python main.py

import cv2                     # OpenCV: 读摄像头、显示画面、画框
import sys                     # sys: 系统函数（退出程序用）
import os                      # os: 路径处理
import time                    # time: 计算帧率

# 把当前目录加入 Python 搜索路径，确保能找到同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入本项目中的其他模块
from detector import FaceDetector    # 人脸检测器（MTCNN）
from recognizer import FaceRecognizer  # 人脸特征提取器（InceptionResnetV1）
from face_db import FaceDB           # 人脸数据库（JSON 存储+余弦相似度匹配）
from utils import draw_face_box, draw_fps  # 工具函数（画框、显示帧率）


def main():
    # 主函数：程序入口
    # 流程: 检测 GPU → 加载模型 → 打开摄像头 → 循环识别 → 退出清理
    print("=" * 50)
    print("  实时人脸识别系统")
    print("  按 'q' — 退出")
    print("  按 'r' — 快速注册")
    print("  按 '+' / '-' — 调整阈值")
    print("=" * 50)

    device = "cuda" if _check_cuda() else "cpu"  # 检测是否有 GPU，没有就用 CPU
    print(f"\n使用设备: {device}")

    print("正在加载模型...")
    try:
        detector = FaceDetector(device=device)         # 初始化 MTCNN 检测器
    except Exception as e:
        print(f"检测器初始化失败: {e}, 降级到 CPU")    # GPU 不行就 CPU
        detector = FaceDetector(device="cpu")

    try:
        recognizer = FaceRecognizer(device=device)     # 初始化特征提取器
    except Exception as e:
        print(f"识别器初始化失败: {e}, 降级到 CPU")
        recognizer = FaceRecognizer(device="cpu")

    face_db = FaceDB()           # 加载人脸数据库

    cap = cv2.VideoCapture(0)    # 打开摄像头，0 = 默认摄像头（内置摄像头）
    if not cap.isOpened():       # 如果打不开
        print("错误: 无法打开摄像头! 请检查摄像头是否被其他程序占用。")
        sys.exit(1)              # 退出程序，返回错误码 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 设置画面宽度 640 像素
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # 设置画面高度 480 像素

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))   # 获取实际宽度
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 获取实际高度
    print(f"摄像头已打开 ({actual_w}x{actual_h})")
    print(f"已注册人数: {face_db.get_person_count()}")
    print(f"当前阈值: {face_db.threshold}")
    print("\n启动识别...\n")

    prev_time = time.time()      # 记录上一帧的时间（用于 FPS 计算）
    fps = 0                       # 初始帧率
    threshold = face_db.threshold  # 当前阈值（可以通过 +/- 调整）

    while True:                   # 主循环：不断读取摄像头画面
        ret, frame = cap.read()    # 从摄像头读一帧
        if not ret:                # 如果读取失败
            print("警告: 读取帧失败")
            continue               # 跳过这一帧，继续下一帧

        frame = cv2.flip(frame, 1)   # 水平翻转（像照镜子一样自然）

        # 计算 FPS（每秒处理多少帧画面）
        curr_time = time.time()        # 当前时间
        elapsed = curr_time - prev_time  # 距离上一帧过了多少秒
        prev_time = curr_time          # 更新上一帧时间
        if elapsed > 0:                # 防止除以 0
            instant_fps = 1.0 / elapsed   # 瞬时帧率（1秒 ÷ 每帧耗时）
            if fps > 0:
                # 指数平滑: 新值 = 90% 旧值 + 10% 新采样
                # 这样帧率数字不会每帧剧烈跳动
                fps = 0.9 * fps + 0.1 * instant_fps
            else:
                fps = instant_fps        # 第一帧直接用瞬时值

        faces = detector.detect(frame)   # 检测人脸 → 返回人脸列表

        for face in faces:               # 遍历检测到的每张人脸
            embedding = recognizer.extract(face["face_img"])  # 提取 512 个数字

            if embedding is None:        # 如果特征提取失败
                # 在画面上标 "Error"
                draw_face_box(frame, face["bbox"], name="Error", confidence=0,
                              landmarks=face.get("landmarks"))
                continue                 # 跳过这张脸

            # 跟人脸库比对，返回（人名, 相似度）
            name, score = face_db.match(embedding, threshold=threshold)

            # 在画面上画框 + 名字 + 相似度
            draw_face_box(frame, face["bbox"],
                          name=name, confidence=score,
                          landmarks=face.get("landmarks"))

            if name != "Unknown":        # 如果识别出来了
                print(f"识别: {name} (相似度: {score:.3f})")  # 控制台输出

        # 显示 FPS 和状态信息
        draw_fps(frame, fps)
        _draw_status(frame, face_db, threshold)
        cv2.imshow("Real-time Face Recognition", frame)  # 显示画面

        key = cv2.waitKey(1) & 0xFF       # 等待 1 毫秒，检测键盘输入

        if key == ord("q"):               # 按 q → 退出
            print("\n退出识别系统。")
            break

        elif key == ord("r") and faces:   # 按 r → 快速注册当前人脸
            _quick_register(faces, recognizer, face_db)

        elif key in (ord("+"), ord("=")):  # 按 + → 提高阈值（更严格）
            threshold = min(0.99, threshold + 0.05)  # 最多到 0.99
            face_db.threshold = threshold
            print(f"阈值已调整: {threshold:.2f}")

        elif key == ord("-"):             # 按 - → 降低阈值（更宽松）
            threshold = max(0.30, threshold - 0.05)  # 最少到 0.30
            face_db.threshold = threshold
            print(f"阈值已调整: {threshold:.2f}")

    # 退出循环后清理
    cap.release()                 # 释放摄像头
    cv2.destroyAllWindows()       # 关闭所有 OpenCV 窗口
    face_db.save()                # 保存人脸数据库
    print("系统已退出。")


def _draw_status(frame, face_db: FaceDB, threshold: float):
    # 在画面底部显示当前状态: 已注册人数 + 当前阈值
    status = f"Registered: {face_db.get_person_count()} | Threshold: {threshold:.2f}"
    y = frame.shape[0] - 10       # 画面底部往上 10 像素
    cv2.putText(frame, status, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


def _quick_register(faces: list, recognizer: FaceRecognizer, face_db: FaceDB):
    # 快速注册: 不退出程序，直接在控制台输入名字注册当前帧的人脸
    if not faces:                  # 如果当前画面没检测到人脸
        print("[注册] 当前帧未检测到人脸")
        return

    for i, face in enumerate(faces):  # 遍历每个人脸
        print(f"\n[快速注册] 检测到第 {i+1} 张人脸 (置信度: {face['confidence']:.2f})")
        name = input("请输入姓名 (回车跳过): ").strip()  # 控制台输入名字
        if not name:               # 如果直接回车（空名字）
            print("  已跳过")
            continue               # 跳过这个人脸

        embedding = recognizer.extract(face["face_img"])  # 提取特征
        if embedding is not None:   # 提取成功
            face_db.add_face(name, embedding)  # 存入数据库
            print(f"  ✓ {name} 注册成功")
        else:                       # 提取失败
            print(f"  ✗ 特征提取失败")


def _check_cuda() -> bool:
    # 检查 NVIDIA GPU 是否可用
    # 有 GPU → 用 cuda 加速（速度快好几倍）
    # 没 GPU → 用 CPU（也能跑，慢一点）
    try:
        import torch                       # 导入 PyTorch
        available = torch.cuda.is_available()  # 检查 CUDA 是否可用
        if available:                      # 如果可用
            print(f"检测到 GPU: {torch.cuda.get_device_name(0)}")  # 打印显卡型号
        return available
    except ImportError:                    # 如果没有安装 PyTorch
        return False


if __name__ == "__main__":
    main()   # 程序入口: 只有直接运行这个文件时才执行 main()
