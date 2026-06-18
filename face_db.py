
# face_db.py — 人脸数据库管理
# 使用框架: NumPy + 标准库 (json, os)
# 作用: 存储人脸特征、删除、列出、匹配识别
# 数据格式: {"人名": [[512个数字], [512个数字]], ...}

import json                   # json: 把 Python 字典和 JSON 文本互相转换
import os                     # os: 操作系统功能，这里只用到了检查文件是否存在
import numpy as np            # NumPy: 数组运算
from typing import Dict, List, Tuple  # 类型标注（方便阅读，不影响运行）
from utils import cosine_similarity   # 从工具箱导入余弦相似度函数


class FaceDB:
    # 人脸数据库管理器
    # 封装了 JSON 文件的读写、人脸的增删查改、余弦相似度匹配

    def __init__(self, db_path: str = "face_db.json", threshold: float = 0.6):
        # 初始化: 创建或加载人脸数据库
        # db_path: JSON 数据库文件的路径，默认 "face_db.json"
        # threshold: 识别阈值，默认 0.6
        #   相似度 ≥ 0.6 → 判为同一个人
        #   相似度 < 0.6 → 判为陌生人
        self.db_path = db_path        # 记住数据库文件路径
        self.threshold = threshold     # 记住阈值
        # self.data 是核心数据，结构: {"张三": [[512数字], [512数字]], "李四": [[512数字]]}
        self.data: Dict[str, List[list]] = {}  # 初始化为空字典
        self._load()                  # 从 JSON 文件加载已有数据
        print(f"[FaceDB] 人脸库已加载 ({len(self.data)} 人, 阈值={threshold})")

    def _load(self):
        # 从 JSON 文件读取数据到内存
        # 文件不存在 → 空库，文件损坏 → 空库（不崩溃）
        if os.path.exists(self.db_path):    # 检查文件是否存在
            try:                            # 尝试读取
                # open() = 打开文件，"r" = 只读模式
                # encoding="utf-8" = 用 UTF-8 编码（支持中文人名）
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)  # json.load() = 从文件解析 JSON → Python 字典

                if not isinstance(self.data, dict):  # 如果读出来的不是字典格式
                    print("[FaceDB] 警告: 数据库格式异常，重置为空库")
                    self.data = {}            # 重置为空字典

            except (json.JSONDecodeError, IOError) as e:  # JSON 损坏 或 无法读取
                print(f"[FaceDB] 警告: 加载数据库失败 ({e})，初始化为空库")
                self.data = {}                # 重置为空字典
        else:                               # 文件不存在（第一次运行）
            print("[FaceDB] 数据库文件不存在，创建新库")
            self.data = {}                  # 初始化为空字典

    def save(self):
        # 把 self.data 写回 JSON 文件（持久化保存）
        # 不保存的话，下次启动程序数据就丢了
        try:
            # "w" = 写入模式，会覆盖原有文件
            with open(self.db_path, "w", encoding="utf-8") as f:
                # json.dump() = 把 Python 字典写入文件（转成 JSON 格式）
                # ensure_ascii=False: 允许直接写中文（否则 "张三" 会变成 Unicode 转义）
                # indent=2: 缩进 2 格，让 JSON 文件人类可读
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            print(f"[FaceDB] 数据库已保存 → {self.db_path}")
            return True   # True = 保存成功

        except IOError as e:      # 写入失败（磁盘满、权限不够等）
            print(f"[FaceDB] 保存失败: {e}")
            return False          # False = 保存失败

    def add_face(self, name: str, embedding: np.ndarray) -> bool:
        # 注册一张人脸: 把 512 个特征数字存到数据库
        # name: 人名
        # embedding: 512 个数字的 NumPy 数组（来自 recognizer.extract()）
        # 返回: True=成功, False=失败
        if embedding is None:     # 如果特征向量是空的
            print(f"[FaceDB] 添加失败: embedding 为空")
            return False

        emb_list = embedding.flatten().tolist()
        # flatten() = 压扁成一维（防止传入的是二维数组）
        # tolist()  = NumPy 数组 → Python 列表
        # JSON 不认识 NumPy 格式，必须转成 Python 列表才能存

        if name not in self.data:     # 如果这个人是第一次注册
            self.data[name] = []       # 给他创建一个空列表（准备放多张照片）

        self.data[name].append(emb_list)  # 把 512 个数字加到这个人的列表里

        print(f"[FaceDB] 已添加: {name} (当前 {len(self.data[name])} 张)")
        return self.save()            # 保存到文件，返回保存结果

    def remove_person(self, name: str) -> bool:
        # 从数据库中删除某人所有记录
        # name: 要删除的人名
        if name in self.data:       # 如果这个人存在
            del self.data[name]      # del = 从字典中删除这个键值对
            print(f"[FaceDB] 已删除: {name}")
            return self.save()       # 保存并返回结果
        else:                       # 没有这个人
            print(f"[FaceDB] 未找到: {name}")
            return False

    def list_people(self) -> List[Tuple[str, int]]:
        # 列出所有已注册人员
        # 返回: [("张三", 3), ("李四", 1)] 按名字排序
        # 列表推导式: 遍历 self.data 的每个键值对
        # name = 人名, embs = 该人的所有 embedding 列表
        # len(embs) = 该人注册了多少张照片
        result = [(name, len(embs)) for name, embs in self.data.items()]
        return sorted(result, key=lambda x: x[0])  # 按人名排序

    def get_person_count(self) -> int:
        # 返回已注册的总人数
        return len(self.data)   # 字典有多少个 key = 多少人

    def match(
        self, embedding: np.ndarray, threshold: float = None
    ) -> Tuple[str, float]:
        # ⭐ 核心方法: 把待识别的人脸跟库里所有人比对，找到最像的那个
        # embedding: 待识别的 512 维特征向量
        # threshold: 覆盖默认阈值，不传就用 self.threshold（0.6）
        # 返回: (人名, 相似度分数)，没找到就 ("Unknown", 最高分)
        if threshold is None:       # 如果没传阈值
            threshold = self.threshold  # 用默认值

        if embedding is None:       # 如果特征向量为空
            return "Unknown", 0.0   # 直接返回不认识

        if not self.data:           # 如果数据库为空（还没注册任何人）
            return "Unknown", 0.0   # 返回不认识

        best_name = "Unknown"       # 当前找到的最匹配的人名，初始 = 不认识
        best_score = 0.0            # 当前最高相似度，初始 = 0

        # 两层循环: 遍历每个人的每张照片
        for name, embeddings in self.data.items():  # 外层: 遍历每个人
            for stored_emb in embeddings:           # 内层: 遍历这个人的每张照片
                # cosine_similarity() 来自 utils.py
                # 比较两个 512 维向量的"方向有多接近"
                # 返回 0~1 的值，越接近 1 越像
                score = cosine_similarity(embedding, np.array(stored_emb))

                if score > best_score:  # 如果比当前最高分还高
                    best_score = score   # 更新最高分
                    best_name = name     # 更新最匹配的人名

        # 循环结束后，best_name 就是数据库里最像的人
        if best_score >= threshold:     # 最高分 ≥ 阈值
            return best_name, best_score  # 认出来了，返回名字和分数
        else:                           # 最高分 < 阈值
            return "Unknown", best_score  # 不够像，返回 "不认识" 和分数
