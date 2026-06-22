import multiprocessing
import re
from typing import List
import tempfile
import ast
import subprocess
import sys

from utils import *

codehelper = """
def is_palindrome(string: str) -> bool:
    return string == string[::-1]

def poly(xs: list, x: float):
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])

def encode_cyclic(s: str):
    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]
    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]
    return "".join(groups)

def encode_shift(s: str):
    return "".join([chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s])
"""

PY_IMPORT_HELPER = [
    "import math",
    "import re",
    "import sys",
    "import copy",
    "import datetime",
    "import itertools",
    "import collections",
    "import heapq",
    "import statistics",
    "import functools",
    "import hashlib",
    "import numpy",
    "import numpy as np",
    "import string",
    "from typing import *",
    "from collections import *",
    codehelper,
]


class Pyexecutor:
    def __init__(self):
        self.template = None
        pass

    def execute_code(self, code_str: str, timeout: int = 10):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as temp_file:
            temp_file.write(code_str)
            temp_file_path = temp_file.name

        result_data = {"stdout": "", "stderr": "", "returncode": 0, "success": False}

        try:
            process = subprocess.run(
                [sys.executable, temp_file_path],
                capture_output=True,  
                text=True,  
                timeout=timeout, 
            )

            result_data["stdout"] = process.stdout
            result_data["stderr"] = process.stderr
            result_data["returncode"] = process.returncode
            result_data["success"] = process.returncode == 0

        except subprocess.TimeoutExpired:
            result_data["stderr"] = (
                f"Error: Execution timed out after {timeout} seconds."
            )
            result_data["returncode"] = -1
        except Exception as e:
            result_data["stderr"] = f"System Error: {str(e)}"
            result_data["returncode"] = -1
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

        return result_data["success"], result_data["stderr"]

    def test_mbpp(self, test_list, code, entrypoint, timeout=3):
        test_list_code = "\n".join(test_list)
        func_names = []

        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                func_names.append(node.name)

        if not func_names:
            return 0, "syntax error: no function defined"


        code = code.replace(func_names[0], entrypoint)
        import_helper = "\n".join(PY_IMPORT_HELPER)
        template = f"{import_helper}\n{code}\n{test_list_code}\n"

        self.template = template
        return self.execute_code(template, timeout)

    def test_humaneval(self, test, code, entrypoint, timeout=10):
        import_helper = "\n".join(PY_IMPORT_HELPER)
        template = f"{import_helper}\n\n{test}\n{code}\ncheck({entrypoint})\n"
        self.template = template
        return self.execute_code(template, timeout)

    def check_correctness(self, code: str, dataset_name: str, test_list, entrypoint):
        if not code.strip():
            return 0, ""

        result = None
        if "mbpp" in dataset_name:
            assert len(test_list) > 0, "Test list is empty. Use mbpp"
            result, error_msg = self.test_mbpp(
                test_list, code, entrypoint=entrypoint, timeout=10
            )
        elif "humaneval" in dataset_name:
            assert test_list is not None, "Test case is None. Use humaneval"
            result, error_msg = self.test_humaneval(
                test_list, code, entrypoint=entrypoint, timeout=3
            )

        return result, error_msg
