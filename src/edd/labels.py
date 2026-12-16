"""The 14-class label set of PyMETA Task C and the mapping from exception classes."""

LABELS = ["No Error", "Logic", "Syntax", "Name", "Type", "Indentation", "UnboundLocal",
          "Key", "Index", "Recursion", "EOF", "Value", "Tab", "Other"]
LABEL_INDEX = {y: i for i, y in enumerate(LABELS)}

PARSE_LABELS = {"Syntax", "Indentation", "Tab"}

# Runtime exception class -> label. Six low-frequency classes are merged into Other.
EXCEPTION_LABEL = {
    "NameError": "Name",
    "UnboundLocalError": "UnboundLocal",
    "TypeError": "Type",
    "KeyError": "Key",
    "IndexError": "Index",
    "RecursionError": "Recursion",
    "EOFError": "EOF",
    "ValueError": "Value",
    "AttributeError": "Other",
    "ZeroDivisionError": "Other",
    "RuntimeError": "Other",
    "MemoryError": "Other",
    "ModuleNotFoundError": "Other",
    "ImportError": "Other",
    "SyntaxWarning": "Other",
}


def exception_label(cls: str) -> str:
    return EXCEPTION_LABEL.get(cls, "Other")


def parse_label(cls: str) -> str:
    """CPython reports the most specific class: TabError < IndentationError < SyntaxError."""
    if cls == "TabError":
        return "Tab"
    if cls == "IndentationError":
        return "Indentation"
    return "Syntax"


# Display names used in the Chinese prompts and feedback.
LABELS_ZH = {
    "No Error": "无错误", "Logic": "逻辑错误", "Syntax": "语法错误", "Name": "名称错误",
    "Type": "类型错误", "Indentation": "缩进错误", "UnboundLocal": "局部变量未绑定错误",
    "Key": "键错误", "Index": "索引错误", "Recursion": "递归错误", "EOF": "输入结束错误",
    "Value": "值错误", "Tab": "制表符错误", "Other": "其他错误",
}
