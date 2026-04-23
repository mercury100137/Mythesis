# 全局配置

import os

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = r"C:\Users\w2840\Desktop\你是谁"
MIND_DEV_DIR = os.path.join(DATA_DIR, "MINDsmall_dev")
MIND_TRAIN_DIR = os.path.join(DATA_DIR, "MINDsmall_train")

# 数据文件名
NEWS_FILE = "news.tsv"
BEHAVIORS_FILE = "behaviors.tsv"
ENTITY_EMB_FILE = "entity_embedding.vec"
RELATION_EMB_FILE = "relation_embedding.vec"

# 实验参数
TOP_K = 20  # 推荐列表长度
SLIDING_WINDOW_SIZE = 7  # 滑动窗口天数
TREND_WINDOW_SIZE = 14  # 趋势分析窗口
MIN_HISTORY_LENGTH = 5  # 最少点击数

# 算法列表
ALGORITHMS = [
    "NRMS", "NAML", "LSTUR", "DKN", "TANR", "NPA", "HiFiArk"
]

# 指标名称
METRICS = {
    "entropy": "H@K",
    "variety": "N@K",
    "repeat_rate": "R"
}

# AHP参数
AHP_CONSISTENCY_THRESHOLD = 0.1

# 报告输出目录
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
