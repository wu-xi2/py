
# camera_client.py — 摄像头客户端（远程模式用）
# 使用框架: OpenCV (cv2) + requests
# 作用: 本地摄像头拍画面 → 发到服务器识别 → 显示结果
# 双线程设计: 主线程显示（流畅不卡），后台线程发 HTTP（不阻塞画面）
# 运行: python camera_client.py --url http://192.168.107.185:5000

import argparse                      # argparse: 解析命令行参数
import os                            # os: 路径处理
import sys                           # sys: 系统功能
import time                          # time: 计算帧率
import threading                     # threading: 多线程

import cv2                           # OpenCV: 读摄像头、显示画面
import requests                      # requests: 发 HTTP 请求

# 确保能找到同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import draw_fps           # 工具函数

# --- 线程间共享数据（用 Lock 保证安全访问） ---

last_frame = None                    # 主线程不断更新的最新帧（共享给 HTTP 线程）
frame_lock = threading.Lock()        # 读写 last_frame 时用的锁

last_result = {}                     # HTTP 线程写入的识别结果（共享给主线程）
result_lock = threading.Lock()       # 读写 last_result 时用的锁


def http_worker(url: str, interval: float):
    # 后台线程：每隔 interval 秒发一次最新的帧给服务器
    # url: 服务器识别接口地址（http://xxx:5000/recognize）
    # interval: 拍照间隔（秒）
    global last_frame, last_result

    while True:                      # 无限循环
        time.sleep(interval)         # 等 interval 秒再发下一张

        with frame_lock:             # 拿帧锁，保证线程安全
            if last_frame is None:   # 如果主线程还没准备好
                continue             # 等下一轮
            frame_copy = last_frame.copy()  # 复制一份当前帧

        try:
            # cv2.imencode() = 把 OpenCV 图像编码成 JPEG 格式
            # .jpg: 编码格式，80: 图片质量（0~100，越高越清晰但文件越大）
            _, buffer = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 80])
            # requests.post() = 发送 HTTP POST 请求
            # data=buffer.tobytes(): 把 JPEG 编码结果转成字节发送
            # headers: 告诉服务器这是 JPEG 图片
            resp = requests.post(
                url,                               # 服务器地址
                data=buffer.tobytes(),             # 图片字节数据
                headers={"Content-Type": "image/jpeg"},  # 内容类型
                timeout=5,                         # 超时 5 秒
            )
            if resp.ok:                            # 如果服务器返回成功
                with result_lock:                  # 拿结果锁
                    last_result = resp.json()      # 更新识别结果
        except Exception:
            pass  # 发送失败就跳过，下次再发，不影响主线程显示


def main():
    # 主函数：摄像头客户端（双线程）
    # 主线程: 读摄像头 + 显示画面
    # 后台线程: http_worker() 发照片到服务器
    global last_frame, last_result

    parser = argparse.ArgumentParser(description="摄像头客户端 - 人脸识别")
    parser.add_argument("--url", default="http://localhost:5000", help="服务器地址")
    parser.add_argument("--interval", type=float, default=1.0, help="拍照间隔（秒）")
    parser.add_argument("--cam", type=int, default=0, help="摄像头编号")
    args = parser.parse_args()

    print("=" * 50)
    print("  摄像头客户端 (流畅版)")
    print(f"  服务器: {args.url}/recognize")
    print(f"  间隔: {args.interval} 秒")
    print("  按 'q' 退出，按 'r' 注册当前画面中的人脸")
    print("=" * 50)

    cap = cv2.VideoCapture(args.cam)     # 打开摄像头
    if not cap.isOpened():               # 打不开就退出
        print("错误: 无法打开摄像头!")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 关掉摄像头的自动调节（防止画面忽明忽暗）
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # 关闭自动对焦
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)     # 关闭自动白平衡

    # 启动后台线程（发照片到服务器）
    t = threading.Thread(
        target=http_worker,              # 线程要执行的函数
        args=(f"{args.url}/recognize", args.interval),  # 函数的参数
        daemon=True,                     # 设为守护线程: 主线程退出时自动结束
    )
    t.start()                            # 启动线程

    prev_time = time.time()
    fps = 0

    while True:                          # 主循环：读摄像头 + 显示
        ret, frame = cap.read()          # 读一帧
        if not ret:
            continue

        frame = cv2.flip(frame, 1)       # 水平翻转

        # 把最新帧共享给 HTTP 线程
        with frame_lock:
            last_frame = frame.copy()

        # 计算 FPS
        curr_time = time.time()
        elapsed = curr_time - prev_time
        prev_time = curr_time
        # 指数平滑: fps = 0.9*旧值 + 0.1*新采样
        fps = 0.9 * fps + 0.1 * (1.0 / elapsed) if fps > 0 else (1.0 / elapsed if elapsed > 0 else 0)

        # 从 HTTP 线程拿最新的识别结果
        with result_lock:
            result = last_result

        # 提取结果中的信息
        name = result.get("name", "")        # 识别出的人名
        score = result.get("score", 0)       # 相似度
        face_count = result.get("face_count", 0)  # 检测到的人脸数

        if face_count and face_count > 0:   # 如果有检测到人脸
            if name:                         # 如果识别出了名字
                label = f"{name} ({score:.2f})"  # 显示 "张三 (0.85)"
                color = (0, 255, 0)          # 绿色
            else:                            # 没识别出来
                label = f"Unknown ({score:.2f})"
                color = (0, 0, 255)          # 红色
        else:                               # 无人脸
            label = "No Face"
            color = (255, 255, 0)            # 青色

        # 在画面上显示识别结果
        cv2.putText(frame, label, (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        draw_fps(frame, fps)                # 显示帧率

        cv2.imshow("Face Recognition Client", frame)  # 显示画面

        key = cv2.waitKey(1) & 0xFF          # 检测按键

        if key == ord("q"):                  # 按 q → 退出
            break

        elif key == ord("r"):                # 按 r → 注册当前画面的人脸
            with frame_lock:                 # 拿帧锁，获取最新帧
                if last_frame is not None:
                    reg_frame = last_frame.copy()
                else:
                    reg_frame = None

            if reg_frame is not None:
                _register_face(args.url, reg_frame)  # 发送注册请求

    cap.release()                           # 释放摄像头
    cv2.destroyAllWindows()                 # 关闭窗口
    print("客户端已退出")


def _register_face(server_url: str, frame):
    # 向服务器发送注册请求（按 r 键时调用）
    # server_url: 服务器基地址
    # frame: 要注册的人脸画面
    name = input("\n请输入姓名注册: ").strip()  # 控制台输入姓名
    if not name:
        print("已取消注册")
        return

    # 编码成 JPEG
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

    try:
        # POST 到服务器的 /api/register 接口
        resp = requests.post(
            f"{server_url}/api/register",      # 完整的注册接口地址
            files={"image": ("face.jpg", buffer.tobytes(), "image/jpeg")},  # 上传图片
            data={"name": name},               # 同时提交姓名
            timeout=10,
        )
        if resp.ok:                            # 请求成功
            data = resp.json()
            if data.get("success"):
                print(f"  ✓ {name} 注册成功!")
            else:
                print(f"  ✗ 注册失败: {data.get('error', '未知错误')}")
        else:
            print(f"  ✗ 请求失败: {resp.status_code}")
    except Exception as e:
        print(f"  ✗ 网络错误: {e}")


if __name__ == "__main__":
    main()   # 程序入口
