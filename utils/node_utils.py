from __future__ import annotations


from typing import Dict, Tuple
from typing import List, Dict, Tuple
import ast
from typing import Tuple, Dict, List, Sequence, Tuple
from functools import lru_cache


from Actions import *


ByteRange = Tuple[int, int]
PosSpan = Tuple[Tuple[int, int], Tuple[int, int]]


def remove_comments(source_code: str, lang, *, keep_newlines: bool = False) -> str:
    norm = _normalize_lang(lang)
    if norm not in ("python", "javascript", "java", "cpp", "go"):
        raise ValueError(f"Unsupported language for comment removal: {lang}")

    if norm == "python":
        return _remove_py_comments(source_code)

    parser = _get_ts_parser(norm)

    src = source_code.encode("utf-8")
    tree = parser.parse(src)

    ranges = _collect_comment_ranges(tree.root_node, src)
    if not ranges:
        return source_code

    merged = _merge_ranges(sorted(ranges))
    out = _apply_removals(src, merged, keep_newlines=keep_newlines)
    return out.decode("utf-8", errors="replace")


def filter_syntax_correct_codes(code_list: List[str], lang: str) -> List[str]:
    norm = _normalize_lang(lang)
    if norm not in ("python", "javascript", "java", "cpp", "go"):
        raise ValueError(f"Unsupported language for comment removal: {lang}")

    if norm == "python":
        valid = []
        for code in code_list:
            try:
                ast.parse(code)
                valid.append(code)
            except SyntaxError:
                continue
        return valid

    parser = _get_ts_parser(norm)

    valid = []
    for code in code_list:
        try:
            tree = parser.parse(code.encode("utf-8"))
        except Exception:
            continue

        root = tree.root_node

        if _ts_tree_is_syntax_ok(root):
            valid.append(code)

    return valid


@lru_cache(maxsize=16)
def _get_ts_parser(lang_name: str):
    try:
        from tree_sitter_language_pack import get_parser
        return get_parser(lang_name)
    except Exception:
        pass

    try:
        from tree_sitter_languages import get_parser

        return get_parser(lang_name)
    except Exception as e:
        raise RuntimeError(
            f"Tree-sitter parser not available for '{lang_name}'. "
            "Try: pip install tree-sitter tree-sitter-language-pack"
        ) from e


def _ts_tree_is_syntax_ok(root) -> bool:
    if getattr(root, "has_error", False):
        return False
    stack = [root]
    while stack:
        n = stack.pop()
        if getattr(n, "is_error", False) or getattr(n, "type", "") == "ERROR":
            return False
        if getattr(n, "is_missing", False):
            return False
        stack.extend(getattr(n, "children", []))
    return True


def _normalize_lang(lang) -> str:
    s = str(lang).strip().lower()
    aliases = {
        "python": "python",
        "py": "python",
        "js": "javascript",
        "javascript": "javascript",
        "java": "java",
        "cpp": "cpp",
        "c++": "cpp",
        "go": "go",
    }
    return aliases.get(s, s)


def _remove_py_comments(source_code: str) -> str:
    parsed = ast.parse(source_code)

    for node in ast.walk(parsed):
        if not isinstance(
            node, (ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef, ast.Module)
        ):
            continue

        if not node.body:
            continue

        if isinstance(node.body[0], ast.Expr):
            expr = node.body[0]
            if isinstance(expr.value, ast.Constant) and isinstance(
                expr.value.value, str
            ):
                node.body.pop(0)
            elif hasattr(ast, "Str") and isinstance(expr.value, ast.Str):
                node.body.pop(0)

    return ast.unparse(parsed)


@lru_cache(maxsize=16)
def _get_ts_parser(lang_name: str):
    try:
        from tree_sitter_language_pack import get_parser

        return get_parser(lang_name)
    except Exception:
        pass

    try:
        from tree_sitter_languages import get_parser

        return get_parser(lang_name)
    except Exception as e:
        raise RuntimeError(
            f"Tree-sitter parser not available for '{lang_name}'.\n"
            "Try: pip install tree-sitter tree-sitter-language-pack"
        ) from e


def _collect_comment_ranges(root, src: bytes) -> List[ByteRange]:
    stack = [root]
    out: List[ByteRange] = []

    while stack:
        node = stack.pop()
        t = getattr(node, "type", "")

        if "comment" in t:
            out.append((node.start_byte, node.end_byte))
        else:
            if getattr(node, "is_extra", False):
                text = src[node.start_byte : node.end_byte]
                if text.startswith(b"//") or text.startswith(b"/*"):
                    out.append((node.start_byte, node.end_byte))

        stack.extend(getattr(node, "children", []))

    return out


def _merge_ranges(ranges: Sequence[ByteRange]) -> List[ByteRange]:
    if not ranges:
        return []
    merged: List[ByteRange] = []
    cur_s, cur_e = ranges[0]
    for s, e in ranges[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _apply_removals(
    src: bytes, ranges: Sequence[ByteRange], *, keep_newlines: bool
) -> bytes:
    if not keep_newlines:
        parts: List[bytes] = []
        last = 0
        for s, e in ranges:
            parts.append(src[last:s])
            last = e
        parts.append(src[last:])
        return b"".join(parts)

    buf = bytearray(src)
    for s, e in ranges:
        for i in range(s, e):
            if buf[i] not in (10, 13):
                buf[i] = 32
    return bytes(buf)


def extract_answer_from_model_completion(completion: str) -> str:
    start = completion.find("```")
    end = completion.find("```", start + 3)

    code_block = completion[start + 3 : end].strip()
    first_newline = code_block.find("\n")
    if first_newline != -1:
        first_line = code_block[:first_newline].strip()
        if len(first_line) < 20 and first_line.isalpha():
            code_block = code_block[first_newline + 1 :]
    return code_block.strip()


def concat_ost_steps(solution_trace: Dict[int, Dict[str, str]]) -> Tuple[str, int]:
    last_tuple_recording = list(solution_trace.values())[0]
    assert "ost_step" in last_tuple_recording.keys()
    if len(last_tuple_recording["ost_step"]) > 0:
        solution_trace_str = ""

        for step_id, step_text in last_tuple_recording["ost_step"].items():
            solution_trace_str += step_text.strip() + "\n"
        return solution_trace_str, step_id + 1
    else:
        return "", 1


def concat_reasoning_steps(
    solution_trace: Dict[int, Dict[str, str]],
) -> Tuple[str, int]:
    steps = ""

    step_list = [step.strip() for step in list(solution_trace["ost_step"].values())]
    if step_list:
        if "<<REASONING_COMPLETE>>" in step_list[-1]:
            step_list[-1] = step_list[-1].replace("<<REASONING_COMPLETE>>", "").strip()
            if step_list[-1] == "":
                step_list = step_list[:-1]
        steps += "\n".join(step_list) + "\n"

    return steps.strip(), len(step_list) + 1


def concat_cpd_steps(
    solution_trace: Dict[int, Dict[str, str]],
) -> str:
    step_list = [step for step in list(solution_trace["cpd_step"].values())]

    cpd_head = [
        "1. Input Analysis:",
        "2. Output Definition:",
        "3. Function Decomposition:",
        "4. Boundary Conditions:",
    ]

    steps = ""
    for i, step in enumerate(step_list):
        if cpd_head[i] not in step:
            steps += f"{cpd_head[i]}\n    {step.strip()}\n"
        else:
            steps += f"{step.strip()}\n"

    return steps.strip(), len(step_list) + 1


def find_valid_solution_nodes(root_node):
    valid_solution_nodes = []

    def recursion(node):
        if node.is_valid_solution_node():
            valid_solution_nodes.append(node)
            return

        if not node.children:
            return

        for child in node.children:
            recursion(child)

    recursion(root_node)

    return valid_solution_nodes


def find_action_sequence(node) -> List[str]:
    action_sequence = []

    current_node = node
    while current_node.parent is not None:
        action_sequence.append(current_node.node_type)
        current_node = current_node.parent

    action_sequence.reverse()
    return action_sequence


def find_best_solution(root_node, evaluator):
    """The function finds the best solution from the solution nodes in the MCTS tree.
    Return: top answer, top solution, confidence of the top answer, the corresponding node of the answer, all solution nodes
    """
    solution_nodes = find_valid_solution_nodes(root_node)

    if len(solution_nodes) == 0:
        return None, None

    def extract_solution_from_node(node):
        if node.node_type is Node_Type.SUBQUESTION:
            return node.subanswer
        elif node.node_type is Node_Type.DIRECT_ANSWER:
            return node.direct_answer
        else:
            return None

    solutions = [extract_solution_from_node(node) for node in solution_nodes]

    top_answer, top_completion, top_completion_id, top_confidence = (
        evaluator.find_most_confident_answer(solutions)
    )
    return (
        top_answer,
        top_completion,
        top_confidence,
        solution_nodes[top_completion_id],
        solution_nodes,
    )


def find_all_solution_nodes(
    root_node,
):
    solution_nodes = find_valid_solution_nodes(root_node)

    return solution_nodes
