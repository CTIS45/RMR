import json


def extract_cpp(row, dataset):
    end_marker = [
        "For example",
        "for example",
        "for examble",
        "For Example",
        "Example",
        "example",
        "It must be implemented like this",
        "{input/output} samples",
        "Examples:",
        "Example:",
        ">>>",
        "next_smallest(",
        "is_nested(",
        "fix_spaces(",
        "simplify(",
        "double_the_difference(",
        "cycpattern_check(",
        "find_max(",
    ]

    task_id = row["task_id"]
    if task_id in [
        "CPP/119",
        "CPP/127",
        "CPP/130",
        "CPP/153",
        "CPP/99",
    ]:
        end_marker.remove("For example")
    if task_id in ["CPP/140", "CPP/127"]:
        end_marker.remove("Example")
    if task_id in ["CPP/127"]:
        end_marker.remove("example")

    prompt = row["prompt"]
    if "/*" in prompt:
        st = prompt.find("/*")
        prompt = prompt[st + 2 :]

        for em in end_marker:
            end = prompt.find(em)
            if end != -1:
                break
        if end == -1:
            end = prompt.find("*/")
    else:
        st = prompt.find("//")
        st += 2
        prompt = prompt[st:]
        st += prompt.find("//")
        prompt = prompt[prompt.find("//") + 2 :]
        end = len(prompt)
    return st + 2, end + st + 2


def extract_java(row, dataset):

    task_id = row["task_id"]
    end_marker = [
        "For example",
        "for example",
        "for examble",
        "For Example",
        "Example",
        "example",
        "It must be implemented like this",
        "[input/output] samples",
        "Examples:",
        "Example:",
        ">>>",
        "for examble:",
        "<p>",
        "isNested(",
        "compareOne(",
        "fixSpaces(",
        "simplify(",
        "doubleTheDifference(",
        "cycpatternCheck(",
        "findMax(",
    ]
    if task_id in [
        "JAVA/119",
        "JAVA/127",
        "JAVA/130",
        "JAVA/153",
        "JAVA/99",
    ]:
        end_marker.remove("For example")
    if task_id in ["JAVA/140", "JAVA/127"]:
        end_marker.remove("Example")
    if task_id in ["JAVA/127"]:
        end_marker.remove("example")

    prompt = row["prompt"]
    if "/**" in prompt:
        if prompt.count("/**") == 1:
            start_marker_idx = prompt.find("/**")
        elif prompt.count("/**") == 2:
            start_marker_idx = prompt.rfind("/**")
        else:
            raise ValueError(
                "Unexpected number of comment blocks in prompt: ", prompt.count("/**")
            )
        for em in end_marker:
            end = prompt.find(em, start_marker_idx + len("/**"))
            if end != -1:
                break
        if end == -1:
            end = prompt.find("*/", start_marker_idx + len("/**"))
            if end == -1:
                raise ValueError("Closing '*/' not found after start marker")

        start = start_marker_idx + len("/**")
        if prompt[start:end].endswith("    "):
            end -= 4
        return start, end
    else:
        raise ValueError("Start marker '/**' not found in prompt")


def extract_go(row, dataset):
    prompt = row["prompt"]
    task_id = row["task_id"]

    end_marker = [
        "For example",
        "for example",
        "for examble",
        "For Example",
        "Example",
        "example",
        "It must be implemented like this",
        "[input/output] samples",
        "Examples:",
        "Example:",
        ">>>",
        "for examble:",
        "<p>",
        "isNested(",
        "compareOne(",
        "fixSpaces(",
        "simplify(",
        "doubleTheDifference(",
        "cycpatternCheck(",
        "findMax(",
    ]
    if task_id in [
        "Go/119",
        "Go/127",
        "Go/130",
        "Go/153",
        "Go/99",
    ]:
        end_marker.remove("For example")
    if task_id in ["Go/140", "Go/127"]:
        end_marker.remove("Example")
    if task_id in ["Go/127"]:
        end_marker.remove("example")

    start = prompt.find("//")
    if task_id == ("Go/10", "Go/38", "Go/50"):
        start = prompt.find("//", start + 2)
    elif task_id == "Go/32":
        first = prompt.find("//", start + 2)
        start = prompt.find("//", first + 2)
    for em in end_marker:
        end = prompt.find(em, start + 2)
        if end != -1:
            break
    if end == -1:
        end = prompt.rfind("//")
        end = prompt.find("\n", end)

    while prompt[start:end].endswith("// \n") or prompt[start:end].endswith("// "):
        if prompt[start:end].endswith("// \n"):
            end -= 4
        elif prompt[start:end].endswith("// "):
            end -= 3
    return start, end


def extract_js(row, dataset):
    task_id = row["task_id"]
    prompt = row["prompt"]
    end_marker = [
        "For example",
        "for example",
        "for examble",
        "For Example",
        "Example",
        "example",
        "It must be implemented like this",
        "[input/output] samples",
        "Examples:",
        "Example:",
        ">>>",
        "for examble:",
        "<p>",
        "isNested(",
        "compareOne(",
        "fixSpaces(",
        "simplify(",
        "doubleTheDifference(",
        "cycpatternCheck(",
        "findMax(",
    ]

    if task_id in [
        "JavaScript/119",
        "JavaScript/127",
        "JavaScript/130",
        "JavaScript/153",
        "JavaScript/99",
    ]:
        end_marker.remove("For example")
    if task_id in ["JavaScript/140", "JavaScript/127"]:
        end_marker.remove("Example")
    if task_id in ["JavaScript/127"]:
        end_marker.remove("example")
    if task_id in ("JavaScript/10", "JavaScript/32", "JavaScript/38", "JavaScript/50"):
        st = prompt.rfind("/*")
    else:
        st = prompt.find("/*")
    for em in end_marker:
        end = prompt.find(em, st + 2)
        if end != -1:
            break
    return st + 2, end


def extract_py(row, dataset):
    """a helper function to extract the start and end of the natural language part of the prompt"""
    prompt = row["prompt"]
    start, end = 0, len(prompt)

    task_id, entry_point = row["task_id"], row["entry_point"]

    end_marker = [
        "For example",
        "for example",
        "for examble",
        "For Example",
        "Example",
        "example",
        "It must be implemented like this",
        "[input/output] samples",
        ">>>",
    ]
    end_marker.append(entry_point + "(")
    if task_id in [
        "HumanEval/119",
        "HumanEval/127",
        "HumanEval/130",
        "HumanEval/153",
        "HumanEval/99",
    ]:
        end_marker.remove("For example")
    if task_id in ["HumanEval/140", "HumanEval/127"]:
        end_marker.remove("Example")
    if task_id in ["HumanEval/127"]:
        end_marker.remove("example")

    start, end = None, None
    start = prompt.find(entry_point)
    if prompt.find(r'"""', start) != -1:
        start = prompt.find(r'"""', start)
        end_marker.append(r'"""')
    else:
        start = prompt.find(r"'''", start)
        assert start != -1
        end_marker.append(r"'''")
    start += 3
    for i, char in enumerate(prompt[start:]):
        if not char.isspace():
            start += i
            break

    for marker in end_marker:
        end = prompt.find(marker, start)
        if end != -1:
            break
    for i in range(len(prompt[start:end])):
        if not prompt[start:end][-i - 1].isspace():
            end -= i
            break

    assert start != -1 and end != -1
    assert (
        prompt[start:end] == prompt[start:end].strip()
    ), "space characters exist in the start or end"

    return start, end


def extract_nlpart(row, dataset_name):
    if "py" in dataset_name.lower():
        return extract_py(row, dataset_name)
    elif "java" in dataset_name.lower():
        return extract_java(row, dataset_name)
    elif "cpp" in dataset_name.lower():
        return extract_cpp(row, dataset_name)
    elif "go" in dataset_name.lower():
        return extract_go(row, dataset_name)
    elif "js" in dataset_name.lower():
        return extract_js(row, dataset_name)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def process_question(question: str, dataset_name: str) -> str:
    if "java" in dataset_name:
        lines = question.splitlines()
        lines = [ln[4:] if ln.startswith("    ") else ln for ln in lines]
        question = "\n".join(lines)
    elif "go" in dataset_name:
        lines = question.splitlines()
        lines = [ln[3:] if ln.strip().startswith("// ") else ln for ln in lines]
        question = "\n".join(lines)
    elif "js" in dataset_name:
        lines = question.splitlines()
        lines = [ln[2:] if ln.strip().startswith("  ") else ln for ln in lines]
        question = "\n".join(lines)
    return question


def get_mbpp_function_signature() -> dict:
    with open("data/mbpp_funcname_funchead.json") as f:
        mbpp_function_signature = json.load(f)
    return mbpp_function_signature


def get_humaneval_question(
    full_prompt: str,
    rephrased_question: str,
    start_idx: int,
    end_idx: int,
    dataset_name: str,
) -> str:
    if "java" in dataset_name:
        lines = rephrased_question.splitlines()
        lines = [("    " + ln) if ln.strip() != "" else ln for ln in lines]
        rephrased_question = "\n".join(lines)
        rephrased_question += "\n"
    elif "go" in dataset_name:
        lines = rephrased_question.splitlines()
        lines = [
            (("// " + ln) if (ln.strip() != "" and not ln.startswith("// ")) else ln)
            for ln in lines
        ]
        rephrased_question = "\n".join(lines)
        rephrased_question += "\n"
    elif "js" in dataset_name:
        lines = rephrased_question.splitlines()
        lines = [
            (("  " + ln) if (ln.strip() != "" and not ln.startswith("  ")) else ln)
            for ln in lines
        ]
        rephrased_question = "\n".join(lines)
        rephrased_question += "\n"
    elif "py" in dataset_name:
        lines = rephrased_question.splitlines()
        if len(lines) > 1:
            lines = [lines[0]] + [("    " + ln) for ln in lines[1:]]
        rephrased_question = "\n".join(lines)
        rephrased_question += "\n"

    modified_question = (
        full_prompt[:start_idx] + rephrased_question + full_prompt[end_idx:]
    )
    return modified_question


def get_mbpp_question(requirement: str, func_head: str, test_case: str) -> str:
    tmp = requirement.split("\n")
    requirement = tmp[0] + "\n" + "\n".join("    " + s for s in tmp[1:])
    s = f"""
def {func_head.strip()}
    '''
    {requirement.strip()}
    for example:
    {test_case.strip()}
    '''
"""
    return s.strip()
