import configparser
from datetime import datetime
import logging
import colorlog
import os
import shutil
import time

import torch
import random
import numpy as np


def read_config(filename):
    """读取配置文件"""
    config = configparser.ConfigParser()
    config.read(filename, encoding="utf-8")
    return config

def init_logging(path,name,loglevel=logging.DEBUG):
    """初始化日志"""
    logformat = "%(asctime)s - %(levelname)s - %(message)s"
    timeStamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # log日志路径检查
    if not os.path.exists(path):
        os.makedirs(path)
    logfile = os.path.join(path, f"{name}_{timeStamp}.log")
    #重置logger
    logging.shutdown()
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(loglevel) # 接收该级别的日志
    # 文件处理器
    file_handler = logging.FileHandler(filename=logfile,mode="w",encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(logformat))
    file_handler.setLevel(loglevel) # 输出该级别的日志
    logger.addHandler(file_handler)
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(colorlog.ColoredFormatter('%(log_color)s'+logformat))
    console_handler.setLevel(loglevel) # 输出该级别的日志
    logger.addHandler(console_handler)
    return True

def get_project_dir():
    """获取项目路径"""
    current_file = os.path.abspath(__file__)  # utils.py的绝对路径
    project_root = os.path.dirname(current_file)  # 项目根目录
    return os.path.normpath(project_root)

def delete_folder(folder_path, missing_ok=True):
    """
    Delete a folder and all files/subfolders inside it.

    Args:
        folder_path: Target folder path.
        missing_ok: If True, return False when the folder does not exist.

    Returns:
        True if the folder was deleted, False if it did not exist.
    """
    if folder_path is None or str(folder_path).strip() == "":
        raise ValueError("folder_path cannot be empty")

    abs_path = os.path.abspath(folder_path)
    drive, tail = os.path.splitdrive(abs_path)
    normalized_tail = tail.rstrip(os.sep)
    if normalized_tail in ("", os.sep):
        raise ValueError(f"Refuse to delete root directory: {abs_path}")

    if not os.path.exists(abs_path):
        if missing_ok:
            return False
        raise FileNotFoundError(abs_path)

    if not os.path.isdir(abs_path):
        raise NotADirectoryError(abs_path)

    if os.path.islink(abs_path):
        raise ValueError(f"Refuse to delete directory symlink: {abs_path}")

    shutil.rmtree(abs_path)
    logging.info(f"Deleted folder: {abs_path}")
    return True

def log_title(text, left_num=5, total=80, char='='):
    """
    左对齐、右边整齐、标题左右带空格的美观日志标题
    :param text: 标题文字
    :param left_num: 左边符号数量（默认 5 个 =）
    :param total: 总长度（默认 80，控制台最舒服）
    :param char: 填充符号（= / - / # 都可以）
    """
    prefix = char * left_num + " "  # 左边符号 + 空格
    suffix = " "                   # 右边空格
    remain = total - len(prefix) - len(text) - len(suffix)
    return f"{prefix}{text}{suffix}{char * remain}"

def set_seed(seed=42):
    """
    锁定所有随机数种子，保证结果可复现
    :param seed: 固定种子值，随便填一个整数都行
    """
    # 1. 锁定 Python 自带随机数
    random.seed(seed)
    
    # 2. 锁定 numpy 随机数
    np.random.seed(seed)
    
    # 3. 锁定 PyTorch CPU 随机数
    torch.manual_seed(seed)
    
    # 4. 锁定 PyTorch GPU 随机数（单卡/多卡都锁）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # 5. 锁死 CuDNN 随机性（关键！否则 GPU 运算仍会随机）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 6. 额外：保证多线程也稳定（可选）
    # torch.use_deterministic_algorithms(True)

class Section:
    """文档段落，可递归嵌套。

    content 中可放入：str / Section / Table 
    """

    def __init__(self, title: str = ""):
        self.title = title
        self.content = []

    def add(self, item) -> "Section":
        """添加内容项（str / Section / Table）。"""
        self.content.append(item)
        return self

class Table:
    """Markdown 表格。"""
    def __init__(self, headers: list, rows: list):
        self.headers = headers
        self.rows = rows

class MetricsReport:
    """Markdown 实验报告生成器。
    用法::
        report = MetricsReport(save_dir="./results", title="实验报告")
        report.set_desc("这是整个实验的描述。")
        sec = report.createSection("核心参数")
        sec.add("这是核心参数的说明。")
        sec.add(report.createTable(
            headers=["参数", "值", "说明"],
            rows=[["exp", "a100_b100", "实验名"], ["a", 1.0, "难样本比例"]],
        ))
        report.add(sec)
        report.save()
    """

    def __init__(self, save_dir: str, filename: str = "report", title: str = "实验报告"):
        self.save_dir = save_dir
        self.filename = filename
        self.title = title
        self.desc = ""
        self.sections = []

    def set_desc(self, desc: str) -> "MetricsReport":
        """设置报告描述，渲染在标题与第一节之间。"""
        self.desc = desc
        return self

    def createSection(self, title: str = "") -> Section:
        """创建段落。"""
        return Section(title)

    def createTable(self, headers: list, rows: list) -> Table:
        """创建表格。"""
        return Table(headers, rows)

    def add(self, section: Section) -> "MetricsReport":
        """添加顶层段落。"""
        self.sections.append(section)
        return self

    def save(self, filename: str = None) -> str:
        """渲染并保存为 Markdown 文件。返回文件路径。"""
        os.makedirs(self.save_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        md_path = os.path.join(self.save_dir, filename or f"{self.filename}_{timestamp}.md")

        md = [f"# {self.title}", f"> {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        if self.desc:
            md.append(self.desc)
            md.append("")
        for section in self.sections:
            md.extend(MetricsReport._render(section, level=2))

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        logging.info(f"[报告已保存] {md_path}")
        return md_path

    # 递归渲染
    @staticmethod
    def _render(node, level: int) -> list:
        """递归渲染节点。level = 当前标题层级（2=##, 3=###, ...）。"""
        md = []

        if isinstance(node, str):
            md.append(node)
            md.append("")
            return md

        if isinstance(node, Table):
            return MetricsReport._render_table(node)

        if isinstance(node, Section):
            if node.title:
                md.append(f"{'#' * level} {node.title}")
            for item in node.content:
                md.extend(MetricsReport._render(item, level + 1))
            return md

        return md

    @staticmethod
    def _render_table(table: Table) -> list:
        """渲染表格。"""
        md = []
        if not table.headers:
            return md
        md.append("| " + " | ".join(str(h) for h in table.headers) + " |")
        separators = []
        for h in table.headers:
            h_str = str(h)
            if any(tag in h_str for tag in ("(%)", "率", "数", "count")):
                separators.append("---:")
            else:
                separators.append(":---:")
        md.append("| " + " | ".join(separators) + " |")
        for row in table.rows:
            cells = []
            for v in row:
                if isinstance(v, float):
                    # Keep very small non-zero hyperparameters visible.  Two
                    # decimal places turned values such as 2e-4 into 0.00.
                    if 0 < abs(v) < 0.01:
                        mantissa, exponent = f"{v:.6e}".split("e")
                        mantissa = mantissa.rstrip("0").rstrip(".")
                        value = f"{mantissa}e{int(exponent)}"
                    else:
                        value = f"{v:.2f}"
                    cells.append(value)
                else:
                    cells.append(str(v))
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
        return md
