import os
from argparse import ArgumentParser
import ast

from Evaluator import *
from utils import *


def extract_trace(data_item: List[Dict]) -> List[str]:
    res = []
    for item in data_item:
        trace = item["trace"]
        if "direct_answer" in trace:
            assert (
                trace["direct_answer"]["text"].strip() is not None
            ), "No direct answer found in trace."
            res.append(trace["direct_answer"]["text"])
    return res


def extract_completions(data_item):
    res = []
    for item in data_item:
        res.append(data_item[item]["model_solution"])
    return res


def eval_single_item(
    task_id: int,
    difficulty: str,
    result_path: str,
    dataset_name: str,
    test_list: List[str],
    entrypoint: str,
    evaluator,
    verbose: bool = False,
) -> dict:
    data_item = {}
    solution_candidates = read_jsonl(
        os.path.join(result_path, f"Task_id_{task_id}_all_solutions.jsonl")
    )
    solution_candidates = extract_trace(solution_candidates)
    filtered_solution_candidates = solution_candidates
    model_answer, _, _ = evaluator.find_most_confident_answer(
        filtered_solution_candidates
    )
    result, error_msg = evaluator.check_correctness(
        model_answer,
        dataset_name,
        test_list,
        entrypoint,
        difficulty=difficulty,
        id=task_id,
    )
    # 测试所有 candidates
    print_eval_result(
        task_id,
        result,
        evaluator.executor.template,
        error_msg,
        verbose,
    )
    all_candidates_results = []


    data_item["task_id"] = task_id
    data_item["correct"] = result
    data_item["predict_answer"] = evaluator.executor.template
    data_item["error_msg"] = error_msg
    data_item["all_candidates_results"] = all_candidates_results

    return data_item


def eval_exp(
    result_path: str,
    dataset_name: str,
    eval_result_dir: str,
    lang: str,
    verbose: bool = False,
):
    dataset_path = f"./data/{dataset_name}.jsonl"
    dataset = read_jsonl(dataset_path)

    gene_result_dir = result_path
    if "apps" in dataset_name:
        evaluator = APPSEvaluator()
    else:
        evaluator = PythonEvaluator()

    for i, item in enumerate_resume(dataset, eval_result_dir):
        task_id = item["task_id"]

        if "humaneval" in dataset_name:
            task_id = item["task_id"]
            if "/" in str(task_id):
                task_id = task_id.split("/")[-1]
            test_list = item["test"]
            entrypoint = item["entry_point"] if "entry_point" in item else ""
        elif "mbpp" in dataset_name:
            task_id = item["task_id"]
            test_list = item["test_list"]
            if isinstance(test_list, str):
                test_list = ast.literal_eval(test_list)
            funcsig_dict = get_mbpp_function_signature()
            entrypoint = funcsig_dict[str(task_id)]["func_name"]
        elif "apps" in dataset_name:
            task_id = item["id"]
            test_list = item["input_output"]
            if isinstance(test_list, str):
                test_list = ast.literal_eval(test_list)
            entrypoint = None
            difficulty = item["difficulty"]
        else:
            raise NotImplementedError(f"Dataset {dataset_name} is not supported.")

        dta = eval_single_item(
            task_id=task_id,
            difficulty=difficulty if "difficulty" in item else None,
            result_path=gene_result_dir,
            dataset_name=dataset_name,
            test_list=test_list,
            entrypoint=entrypoint,
            evaluator=evaluator,
            verbose=verbose,
        )
        write_jsonl(
            os.path.join(eval_result_dir, "eval_results.jsonl"), [dta], append=True
        )

    data_list = read_jsonl(os.path.join(eval_result_dir, "eval_results.jsonl"))

    if "apps" in dataset_name:
        detial_lists = [item["correct"] for item in data_list]

        diff_score_dict = {}
        diff_pass_dict = {}
        finished_task_ids = set()
        for result in detial_lists:
            if result["id"] in finished_task_ids:
                continue
            diff = result["difficulty"]
            if diff not in diff_score_dict:
                diff_score_dict[diff] = 0.0
                diff_pass_dict[diff] = 0
            else:
                diff_score_dict[diff] += result["score"]
                diff_pass_dict[diff] += result["passed"]
            finished_task_ids.add(result["id"])

        total_results_dict = {}
        for diff in diff_score_dict.keys():
            total_results_dict[diff] = {
                "avg_score": diff_score_dict[diff]
                / len([r for r in detial_lists if r["difficulty"] == diff]),
                "total_passed_cases": diff_pass_dict[diff],
            }

        with open(os.path.join(eval_result_dir, "acc.json"), "w") as f:
            js = {"total_results": total_results_dict}
            json.dump(js, f, indent=4)

    else:
        accuracy = sum([item["correct"] for item in data_list]) / len(data_list)
        print(f"accuracy: {accuracy}")

        with open(os.path.join(eval_result_dir, "acc.json"), "w") as f:
            js = {"acc": accuracy}
            json.dump(js, f, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--dataset_name", required=True, type=str)

    parser.add_argument("--result_path", type=str, default="gene_result")
    parser.add_argument("--eval_result", type=str, default="eval_result")
    parser.add_argument("--language", type=str, default="py")

    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if "humaneval" in args.dataset_name:
        assert (
            args.language in args.dataset_name
        ), f"Dataset name {args.dataset_name} does not match language {args.language}"
    assert (
        args.dataset_name in args.result_path
    ), f"Result path {args.result_path} does not contain dataset name {args.dataset_name}"

    eval_result_dir = os.path.join(
        args.eval_result,
        f"{args.result_path.split('/')[1]}",
        f"{args.result_path.split('/')[2]}",
    )
    os.makedirs(eval_result_dir, exist_ok=True)

    recording = vars(args)
    with open(os.path.join(eval_result_dir, "args.json"), "w") as f:
        json.dump(recording, f, indent=4)

    eval_exp(
        result_path=args.result_path,
        dataset_name=args.dataset_name,
        eval_result_dir=eval_result_dir,
        lang=args.language,
        verbose=args.verbose,
    )
