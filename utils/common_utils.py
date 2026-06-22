import os
import random
import json
import jsonlines
from typing import List, Dict, Iterable
import numpy as np
import torch


def fix_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(filename: str) -> List[Dict]:
    data = []
    with jsonlines.open(filename) as reader:
        for obj in reader:
            data.append(obj)
    return data


def write_jsonl(filename: str, data: Iterable[Dict], append: bool = False):
    if append:
        mode = "ab"
    else:
        mode = "wb"
    filename = os.path.expanduser(filename)
    with open(filename, mode) as fp:
        for x in data:
            fp.write((json.dumps(x) + "\n").encode("utf-8"))


def shuffleDict(d):
    keys = list(d.keys())
    random.shuffle(keys)
    shuffled_dict = {key: d[key] for key in keys}
    return shuffled_dict


def enumerate_resume(dataset: List[Dict], result_path: str):
    file_list = os.listdir(result_path)
    if len(file_list) > 0:
        if "eval_results.jsonl" not in file_list:
            for i, item in enumerate(dataset):
                id = item["task_id"]

                if "humaneval" in result_path:
                    assert "/" in id, f"In path {result_path}, humaneval task_id error"
                    id = id.split("/")[1]

                if f"Task_id_{id}_all_solutions.jsonl" in file_list:
                    continue
                yield i, item
        elif "eval_results.jsonl" in file_list:
            count = len(read_jsonl(os.path.join(result_path, "eval_results.jsonl")))
            for i, item in enumerate(dataset):
                if i < count:
                    continue
                yield i, item
        else:
            raise ValueError(f"Unexpected file list in result path: {result_path}")
    else:
        for i, item in enumerate(dataset):
            yield i, item


def verbose_print(s: str, verbose: bool):
    if verbose:
        print(s)


def print_input_to_model(s: str, verbose: bool = False):
    if verbose:
        print(f"**** Input to model:\n{s}")
        print("**** End of input")


def print_output_from_model(s: str, verbose: bool = False):
    if verbose:
        print(f"**** Output from model:\n{s}")
        print("**** End of output")


def print_hint(hint: str, verbose: bool = False):
    if verbose:
        print(f"**** Hint:\n{hint}")
        print("**** End of hint")


def print_eval_result(
    task_id: str,
    result: int,
    model_answer: str,
    error_msg: str,
    verbose: bool = False,
) -> Dict:
    if verbose:
        print(f"---- Eval result for task {task_id} ----")
        print(f"## Correct: {result}")
        print(f"## Model Answer:\n{model_answer}")
        if error_msg:
            print(f"## Error Message:\n{error_msg}")
        print(f"---- End of eval result for task {task_id} ----")
