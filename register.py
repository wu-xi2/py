
# register.py — 人脸注册工具
# 使用框架: OpenCV (cv2) + 本项目各模块
# 作用: 通过摄像头采集人脸 → 输入姓名 → 提取特征 → 存入数据库
# 运行: python register.py

import cv2                     # OpenCV: 读摄像头、显示画面
import sys                     # sys: 退出程序
import os                      # os: 路径处理
import time                    # time: 计算帧率

# 确保能找到同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector import FaceDetector     # 人脸检测器
from recognizer import FaceRecognizer  # 人脸特征提取器
from face_db import FaceDB            # 人脸数据库
from utils import draw_face_box, draw_fps  # 工具函数


def main():
    # 主函数：交互式人脸注册
    # 按 s 采集当前帧人脸 → 输入姓名 → 保存特征到数据库
    print("=" * 50)
    print("  人脸注册工具")
    print("  按 's' — 捕获人脸并注册")
    print("  按 'l' — 列出已注册人员")
    print("  按 'q' — 退出")
    print("=" * 50)

    device = "cuda" if _check_cuda() else "cpu"  # 检测 GPU
    print(f"\n使用设备: {device}")

    try:
        detector = FaceDetector(device=device)          # 加载检测器
    except Exception as e:
        print(f"检测器初始化失败: {e}")
        print("将尝试使用 CPU...")
        detector = FaceDetector(device="cpu")            # 降级到 CPU

    try:
        recognizer = FaceRecognizer(device=device)       # 加载识别器
    except Exception as e:
        print(f"识别器初始化失败: {e}")
        recognizer = FaceRecognizer(device="cpu")        # 降级到 CPU

    face_db = FaceDB()           # 加载人脸数据库

    cap = cv2.VideoCapture(0)    # 打开默认摄像头
    if not cap.isOpened():       # 如果打不开
        print("错误: 无法打开摄像头!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 设置宽度
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # 设置高度

    print(f"\n摄像头已打开 ({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
    print(f"已注册: {face_db.get_person_count()} 人")

    prev_time = time.time()
    fps = 0

    while True:                   # 主循环
        ret, frame = cap.read()    # 读取一帧
        if not ret:
            print("警告: 读取帧失败")
            continue

        frame = cv2.flip(frame, 1)   # 水平翻转（照镜子效果）

        # 计算 FPS
        curr_time = time.time()
        elapsed = curr_time - prev_time
        prev_time = curr_time
        fps = 1.0 / elapsed if elapsed > 0 else 0

        faces = detector.detect(frame)   # 检测人脸

        for face in faces:               # 每个人脸画一个蓝色框（注册模式用蓝色）
            draw_face_box(
                frame, face["bbox"], name="", landmarks=face.get("landmarks")
            )

        # 屏幕底部显示操作提示
        hint = "Press 's' to capture, 'q' to quit, 'l' to list"
        cv2.putText(frame, hint, (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        draw_fps(frame, fps)

        cv2.imshow("Face Registration", frame)  # 显示窗口
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):            # 按 q → 退出
            print("\n退出注册工具。")
            break

        elif key == ord("l"):          # 按 l → 列出已注册人员
            _list_people(face_db)

        elif key == ord("s"):          # 按 s → 注册当前人脸
            if not faces:              # 如果没检测到人脸
                print("未检测到人脸，请对准摄像头后重试。")
                continue

            name = _input_name()       # 控制台输入姓名

            for i, face in enumerate(faces):   # 遍历每个人脸
                embedding = recognizer.extract(face["face_img"])  # 提取特征
                if embedding is not None:       # 提取成功
                    # 如果画面里有多个人，加编号区分: "张三_1", "张三_2"
                    label = name if len(faces) == 1 else f"{name}_{i+1}"
                    face_db.add_face(label, embedding)  # 存入数据库
                    print(f"  ✓ {label} 注册成功 (置信度: {face['confidence']:.2f})")
                else:                           # 提取失败
                    print(f"  ✗ 提取特征失败")

    cap.release()                   # 释放摄像头
    cv2.destroyAllWindows()         # 关闭窗口


def _input_name() -> str:
    # 在控制台读取用户输入的姓名
    # 会一直循环直到输入非空字符串
    while True:
        name = input("请输入姓名: ").strip()  # strip() 去掉首尾空格
        if name:                     # 如果名字不为空
            return name              # 返回名字
        print("姓名不能为空，请重新输入。")  # 空名字就提示重输


def _list_people(db: FaceDB):
    # 在控制台列出所有已注册人员
    people = db.list_people()          # 从数据库获取人员列表
    if not people:                     # 如果没人
        print("\n[已注册人员] 空")
    else:
        print(f"\n[已注册人员] 共 {len(people)} 人:")
        for name, count in people:     # 逐个打印: 名字（照片张数）
            print(f"  - {name} ({count} 张)")


def _check_cuda() -> bool:
    # 检查是否有 NVIDIA GPU 可用
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()    # 程序入口
