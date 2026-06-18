
# server.py — 人脸识别服务器
# 使用框架: Flask + OpenCV + NumPy + 本项目各模块
# 作用: 接收图片 → 识别人脸 → 串口发送给 51 单片机
# 运行: python server.py --no-serial

import argparse                      # argparse: 解析命令行参数
import os                            # os: 路径处理
import sys                           # sys: 系统功能
from datetime import datetime        # datetime: 生成时间戳
from typing import List              # 类型标注

import cv2                           # OpenCV: 图片解码
import numpy as np                   # NumPy: 数组运算
from flask import Flask, jsonify, render_template, request  # Flask: Web 框架

# 确保能找到同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector import FaceDetector     # 人脸检测器
from recognizer import FaceRecognizer  # 特征提取器
from face_db import FaceDB            # 人脸数据库
from serial_comm import SerialComm    # 串口通信

app = Flask(__name__)                 # 创建 Flask 应用实例
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 限制上传最大 10MB

# 全局变量（先设为 None，init_models 和 init_serial 里再赋值）
detector: FaceDetector = None         # 检测器
recognizer: FaceRecognizer = None     # 识别器
face_db: FaceDB = None                # 数据库
serial_comm: SerialComm = None        # 串口通信

history: List[dict] = []              # 识别历史记录列表
MAX_HISTORY = 100                     # 最多保留 100 条


def init_models(device: str = "cpu"):
    # 初始化人脸识别模型
    # device: "cpu" 或 "cuda"
    global detector, recognizer, face_db   # 修改全局变量

    print("正在加载人脸识别模型...")
    try:
        detector = FaceDetector(device=device)   # 加载检测器
    except Exception as e:
        print(f"检测器加载失败: {e}")
        detector = FaceDetector(device="cpu")    # GPU 不行就 CPU

    try:
        recognizer = FaceRecognizer(device=device)  # 加载识别器
    except Exception as e:
        print(f"识别器加载失败: {e}")
        recognizer = FaceRecognizer(device="cpu")

    face_db = FaceDB()                      # 加载人脸库
    print(f"模型加载完成，已注册 {face_db.get_person_count()} 人")


def init_serial(port: str = None, baudrate: int = 9600, no_serial: bool = False):
    # 初始化串口通信
    # no_serial=True → 只用 HTTP 服务，不连串口
    global serial_comm
    if no_serial:                           # 如果指定了无串口模式
        print("[服务器] 以无串口模式运行")
        serial_comm = None
        return

    serial_comm = SerialComm(port=port, baudrate=baudrate)  # 连接串口
    if serial_comm.is_connected:            # 如果连接成功
        serial_comm.send_command("NOFACE", "", 0.0)  # 发送初始信号


def process_image(image_bytes: bytes) -> dict:
    # ⭐ 核心: 处理上传的图片 → 识别 → 发串口 → 返回结果
    # image_bytes: JPEG 图片的二进制数据
    # 返回: {success, name, score, face_count, command, timestamp}
    global detector, recognizer, face_db, serial_comm

    try:
        # np.frombuffer(): 把二进制数据转成 NumPy 数组（一维uint8数组）
        np_arr = np.frombuffer(image_bytes, np.uint8)
        # cv2.imdecode(): 把 JPEG 编码的数组解码成 OpenCV 图像 (BGR格式)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:                   # 如果解码失败（不是合法的 JPEG）
            return {"success": False, "error": "图片解码失败，请确保是 JPEG 格式"}
    except Exception as e:
        return {"success": False, "error": f"图片解码异常: {e}"}

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # 当前时间字符串

    faces = detector.detect(frame)          # 检测人脸

    if not faces:                           # 如果没检测到人脸
        result = {
            "success": True,
            "name": "",                      # 空名字
            "score": 0.0,                    # 0 分
            "face_count": 0,                 # 0 张脸
            "command": "NOFACE::0.00",       # 串口指令
            "timestamp": timestamp,
        }
        _send_serial("NOFACE", "", 0.0)     # 发送"无人脸"指令
        _add_history(result)                 # 记录历史
        return result

    best_name = "Unknown"                    # 当前最匹配的人名
    best_score = 0.0                         # 当前最高分

    for face in faces:                       # 遍历每张人脸
        embedding = recognizer.extract(face["face_img"])  # 提取特征
        if embedding is None:               # 提取失败就跳过
            continue
        name, score = face_db.match(embedding)  # 比对识别
        if score > best_score:              # 如果比当前最高分还高
            best_score = score               # 更新最高分
            best_name = name                 # 更新人名

    if best_name != "Unknown":              # 识别成功
        cmd_type = "OK"
        command = f"OK:{best_name}:{best_score:.2f}"  # 组装串口指令
        print(f"[OK] 识别: {best_name} (相似度: {best_score:.3f})")
    else:                                    # 不认识
        cmd_type = "UNKNOWN"
        command = f"UNKNOWN::{best_score:.2f}"
        print(f"[FAIL] 未识别 (最高相似度: {best_score:.3f})")

    _send_serial(cmd_type, best_name, best_score)  # 发送串口指令

    result = {
        "success": True,
        "name": best_name,
        "score": round(best_score, 4),       # 保留 4 位小数
        "face_count": len(faces),            # 检测到的人脸数量
        "command": command,                  # 给单片机的指令
        "timestamp": timestamp,
    }
    _add_history(result)                     # 记录历史
    return result


def _send_serial(cmd_type: str, name: str, score: float):
    # 发送串口指令（带异常保护，不影响主流程）
    global serial_comm
    if serial_comm and serial_comm.is_connected:  # 如果串口已连接
        try:
            serial_comm.send_command(cmd_type, name, score)
        except Exception as e:                  # 发送出错就打印，不中断
            print(f"[服务器] 串口发送异常: {e}")


def _add_history(result: dict):
    # 将识别结果加到历史记录列表（最新在前面）
    global history
    history.insert(0, result)                  # 在列表开头插入新记录
    if len(history) > MAX_HISTORY:             # 超过最大数量
        history = history[:MAX_HISTORY]         # 只保留前 MAX_HISTORY 条


@app.route("/", methods=["GET"])
def index():
    # 网页仪表盘（GET /）
    return render_template("dashboard.html")   # 返回 HTML 页面


@app.route("/recognize", methods=["POST"])
def recognize():
    # 上传图片识别人脸（POST /recognize）
    # 请求: multipart/form-data (字段 "image") 或 raw JPEG
    # 返回: JSON {success, name, score, ...}
    if "image" in request.files:                # 如果是 multipart 上传
        file = request.files["image"]           # 获取上传的文件
        image_bytes = file.read()                # 读取文件内容
    elif request.data:                          # 如果是 raw 二进制
        image_bytes = request.data               # 直接获取数据
    else:
        return jsonify({"success": False, "error": "未找到图片数据"}), 400

    if not image_bytes:                         # 如果数据为空
        return jsonify({"success": False, "error": "图片数据为空"}), 400

    result = process_image(image_bytes)          # 处理识别
    return jsonify(result)                       # 返回 JSON


@app.route("/api/status", methods=["GET"])
def api_status():
    # 返回服务器状态（GET /api/status）
    global detector, recognizer, face_db, serial_comm

    return jsonify({
        "server": "running",                     # 服务器运行中
        "serial": {                              # 串口状态
            "connected": serial_comm.is_connected if serial_comm else False,
            "port": serial_comm.port if serial_comm else None,
            "baudrate": serial_comm.baudrate if serial_comm else None,
        },
        "face_db": {                             # 人脸库状态
            "person_count": face_db.get_person_count() if face_db else 0,
            "people": face_db.list_people() if face_db else [],
        },
        "device": detector.device if detector else "unknown",  # 计算设备
    })


@app.route("/api/history", methods=["GET"])
def api_history():
    # 返回识别历史记录（GET /api/history）
    # limit: 可选参数，限制返回条数，默认 20
    limit = request.args.get("limit", 20, type=int)
    return jsonify(history[:limit])              # 返回前 limit 条


@app.route("/api/register", methods=["POST"])
def api_register():
    # 注册新人脸（POST /api/register）
    # 请求: multipart/form-data (字段 "image" + "name")
    # 返回: JSON {success, name, message}
    if "image" not in request.files or "name" not in request.form:
        return jsonify({"success": False, "error": "需要 image 和 name 字段"}), 400

    name = request.form["name"].strip()          # 获取姓名，去首尾空格
    if not name:                                 # 名字不能为空
        return jsonify({"success": False, "error": "姓名不能为空"}), 400

    file = request.files["image"]                # 获取上传的图片
    image_bytes = file.read()

    # 解码 JPEG → OpenCV 图像
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:                            # 解码失败
        return jsonify({"success": False, "error": "图片解码失败"}), 400

    faces = detector.detect(frame)               # 检测人脸
    if not faces:                                # 没检测到人脸
        return jsonify({"success": False, "error": "图片中未检测到人脸"}), 400

    # 取最大的人脸（面积最大的那个）来注册
    # key=lambda f: (f["bbox"][2]-f["bbox"][0]) * (f["bbox"][3]-f["bbox"][1])
    # 按人脸框的宽度×高度（面积）排序，取最大的
    largest = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    embedding = recognizer.extract(largest["face_img"])  # 提取特征

    if embedding is None:                        # 特征提取失败
        return jsonify({"success": False, "error": "特征提取失败"}), 500

    face_db.add_face(name, embedding)            # 存入数据库

    return jsonify({"success": True, "name": name, "message": f"{name} 注册成功"})


def main():
    # 主函数：解析参数 → 初始化 → 启动 HTTP 服务
    # 命令行参数解析
    parser = argparse.ArgumentParser(description="人脸识别服务器 - 51 单片机联动")
    parser.add_argument("--port", type=int, default=5000, help="HTTP 服务器端口（默认 5000）")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--serial", type=str, default=None, help="串口端口（如 COM3）")
    parser.add_argument("--baud", type=int, default=9600, help="串口波特率（默认 9600）")
    parser.add_argument("--no-serial", action="store_true", help="无串口模式")
    parser.add_argument("--device", type=str, default="cpu", help="计算设备 cpu/cuda")
    args = parser.parse_args()                   # 解析命令行参数

    print("=" * 50)
    print("  人脸识别服务器 v1.0")
    print("=" * 50)

    device = args.device                         # 获取设备参数
    if device == "cpu":                          # 如果用户没指定 GPU
        try:
            import torch
            if torch.cuda.is_available():         # 但如果真的有 GPU
                device = "cuda"                  # 自动用 GPU
                print(f"[OK] 检测到 GPU: {torch.cuda.get_device_name(0)}")
        except ImportError:
            pass                                 # 没 torch 就忽略

    init_models(device)                          # 加载模型
    init_serial(args.serial, args.baud, args.no_serial)  # 初始化串口

    print(f"\n[启动] 服务器已就绪\n")

    # 启动 Flask HTTP 服务器
    # threaded=True: 支持多线程并发处理请求
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()   # 程序入口
