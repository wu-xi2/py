
# serial_comm.py — 串口通信模块
# 使用框架: pyserial (serial)
# 作用: 通过串口线将识别结果发送给 51 单片机
# 协议: "OK:张三:0.85\n" 纯文本，换行结尾，冒号分隔

import serial                     # pyserial: Python 串口通信库
import serial.tools.list_ports    # 串口工具: 自动搜索可用串口
import threading                  # threading: 线程锁，防止并发写串口
import time                       # time: 延时
from typing import Optional       # Optional: 可选类型（可能是 None）


class SerialComm:
    # 串口通信管理器
    # 封装了串口的自动检测、连接、断开、发送指令

    def __init__(
        self,
        port: str = None,          # 串口名称，如 "COM3"，None=自动检测
        baudrate: int = 9600,      # 波特率，默认 9600（51 单片机常用）
        timeout: float = 1.0,      # 读写超时（秒）
        auto_find: bool = True,    # 是否自动搜索串口
    ):
        # 初始化串口通信
        # 如果指定 port → 直接连那个端口
        # 如果没指定但 auto_find=True → 自动搜索
        # 如果没指定且 auto_find=False → 无串口模式
        self.baudrate = baudrate    # 记住波特率
        self.timeout = timeout      # 记住超时时间
        self.ser: Optional[serial.Serial] = None  # 串口对象，初始为 None
        self.is_connected = False                 # 是否已连接，初始 False
        self._lock = threading.Lock()             # 线程锁（防止多线程同时写串口）

        if port:                    # 如果指定了串口
            self.port = port        # 就用指定的
            self._connect()         # 尝试连接
        elif auto_find:             # 如果没指定但要自动搜索
            self.port = self._find_port()  # 搜索可用串口
            if self.port:                 # 如果找到了
                self._connect()           # 连接
            else:                         # 没找到
                print("[SerialComm] 未检测到串口设备，以无串口模式运行")
                self.port = None
        else:                       # 既没指定也不自动搜索
            self.port = None        # 无串口模式
            print("[SerialComm] 未指定串口端口")

    def _find_port(self) -> Optional[str]:
        # 自动搜索系统所有可用的串口
        # 返回第一个找到的串口名称，没找到返回 None
        try:
            # comports() = 列出系统所有串口设备（返回列表）
            ports = serial.tools.list_ports.comports()
            # 提取每个串口的设备名（如 "COM3"），排序
            available = sorted([p.device for p in ports])
            if available:                           # 如果找到了至少一个串口
                print(f"[SerialComm] 检测到串口: {', '.join(available)}")
                return available[0]                  # 用第一个
            return None                              # 没找到
        except Exception as e:                      # 搜索出错
            print(f"[SerialComm] 串口检测失败: {e}")
            return None

    def _connect(self):
        # 尝试连接到串口
        # 串口配置: 8 数据位, 无校验, 1 停止位（标准配置）
        try:
            # serial.Serial() = 创建串口连接
            # bytesize=8: 8 位数据位
            # parity=NONE: 无校验位
            # stopbits=1: 1 位停止位
            self.ser = serial.Serial(
                port=self.port,              # 串口名
                baudrate=self.baudrate,      # 波特率
                timeout=self.timeout,        # 超时
                bytesize=serial.EIGHTBITS,   # 8 数据位
                parity=serial.PARITY_NONE,   # 无校验
                stopbits=serial.STOPBITS_ONE, # 1 停止位
            )
            self.is_connected = True         # 标记为已连接
            print(f"[SerialComm] [OK] 串口连接成功: {self.port} @ {self.baudrate}bps")
        except Exception as e:              # 连接失败
            self.is_connected = False       # 标记为未连接
            print(f"[SerialComm] [FAIL] 串口连接失败 ({self.port}): {e}")

    def disconnect(self):
        # 断开串口连接（线程安全）
        with self._lock:                    # 加锁，防止并发操作
            if self.ser and self.ser.is_open:  # 如果串口存在且已打开
                self.ser.close()              # 关闭串口
                self.is_connected = False     # 标记为未连接
                print(f"[SerialComm] 串口已断开: {self.port}")

    def reconnect(self):
        # 断开后重新连接（等待 1 秒再试）
        self.disconnect()   # 先断开
        time.sleep(1)       # 等待 1 秒，让系统释放端口
        self._connect()     # 重新连接

    def send_command(self, cmd_type: str, name: str = "", score: float = 0.0) -> bool:
        # ⭐ 发送格式化指令给 51 单片机
        # cmd_type: 指令类型
        #   "OK"      → 识别成功:  OK:张三:0.85\n
        #   "UNKNOWN" → 不认识:    UNKNOWN::0.45\n
        #   "NOFACE"  → 无人脸:    NOFACE::0.00\n
        #   "ERR"     → 出错:      ERR:模型未加载:0.00\n
        # name: 识别出的人名
        # score: 相似度分数
        # 返回 True=发送成功, False=发送失败
        if not self.is_connected or not self.ser or not self.ser.is_open:
            return False   # 没连上串口，直接返回失败

        # 组装指令: f"{cmd_type}:{name}:{score:.2f}\n"
        # 例如: "OK:张三:0.85\n"
        # 51 单片机用串口中断接收，遇到 \n 就认为一条指令结束
        message = f"{cmd_type}:{name}:{score:.2f}\n"

        try:
            with self._lock:                      # 加锁，防止多线程同时写
                # message.encode("utf-8") = 把字符串转成字节（串口只能发字节）
                # .write() = 写入串口发送
                self.ser.write(message.encode("utf-8"))
                self.ser.flush()                  # flush() = 强制发送（不缓存）
            print(f"[SerialComm] → 发送: {message.strip()}")  # 打印发送内容
            return True
        except Exception as e:                    # 发送出错
            print(f"[SerialComm] 发送失败: {e}")
            self.is_connected = False             # 标记为断开
            return False
