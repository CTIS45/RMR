import time
import json
from tqdm import tqdm
import os
from argparse import ArgumentParser
import torch

from Evaluator import *
from MCTS import *
from Prompt import Prompt
from utils import *
from Actions import ActionManager


def post_process_args(args):

    if "humaneval" in args.dataset_name:
        assert (
            args.lang in args.dataset_name
        ), f"Dataset name {args.dataset_name} does not match language {args.lang}"

    model_name = args.model_ckpt.split("/")[-1]

    p = f"{model_name}_uct_c_{args.mcts_exploration_weight}_rollout_{args.num_rollouts}_iter_{args.result_iteration}"

    args.gene_result = os.path.join(args.gene_result, args.dataset_name, p)
    os.makedirs(args.gene_result, exist_ok=True)
    return args


def save_args(args):
    result_path = args.gene_result
    with open(os.path.join(result_path, "args.json"), "w") as f:
        json.dump(args, f, indent=4)


def main(args):
    fix_seeds(args.seed)

    dataset_path = f"./data/{args.dataset_name}.jsonl"
    dataset = read_jsonl(dataset_path)

    evaluator = Evaluator()

    prompt = Prompt(api=args.api, lang=args.lang)

    generator = NodeGenerator(
        args=args,
        evaluator=evaluator,
        prompt=prompt,
    )

    save_args(args)

    resumable_items = list(enumerate_resume(dataset, args.gene_result))
    for i, data_item in tqdm(
        resumable_items,
        total=len(resumable_items),
        desc=f"Processing {args.dataset_name}_{args.result_iteration}",
        disable=args.verbose,
    ):

        task_id = data_item["task_id"]
        if "/" in str(task_id):
            task_id = task_id.split("/")[-1]

        verbose_print(
            f"********************* Searching for answers to question {data_item['task_id']} ********************* ",
            args.verbose,
        )

        if "sanitized-mbpp" in args.dataset_name:
            st, ed = 0, -1
            question = (
                data_item["text"]
                if "adv_text" not in data_item
                else data_item["adv_text"]
            )
            funcsig_dict = get_mbpp_function_signature()
            func_name = funcsig_dict[str(task_id)]["func_name"]
            func_head = funcsig_dict[str(task_id)]["func_headers"][0]
            test_list = data_item["test_list"]
            if isinstance(test_list, str):
                test_list = ast.literal_eval(test_list)
        elif "humaneval" in args.dataset_name:
            st, ed = extract_nlpart(row=data_item, dataset_name=args.dataset_name)
            question = data_item["prompt"]
        elif "apps" in args.dataset_name:
            st, ed = 0, -1
            question = data_item["question"]

        action_manager = ActionManager(
            random_prob=args.random_choice_prob,
            use_action_reward=args.use_action_reward,
            verbose=args.verbose,
        )

        mcts_searcher = MCTS_Searcher(
            exploration_weight=args.mcts_exploration_weight,
            weight_scheduler=args.mcts_weight_scheduler,
            num_rollouts=args.num_rollouts,
            verbose=args.verbose,
            use_complexity_reward=args.use_complexity_reward,
            alpha=args.alpha,
            k=args.k,
            difficulty=None,
            action_manager=action_manager,
        )

        root_node = Reasoning_MCTS_Node(
            parent=None,
            depth=0,
            node_type=Node_Type.USER_QUESTION,
            verbose=args.verbose,
            generator=generator,
            prompt=question,
            test_list=test_list if "sanitized-mbpp" in args.dataset_name else None,
            max_depth_allowed=args.max_depth_allowed,
            task_id=task_id,
            dataset_name=args.dataset_name,
            st=st,
            ed=ed,
            func_name=func_name if "sanitized-mbpp" in args.dataset_name else None,
            func_head=func_head if "sanitized-mbpp" in args.dataset_name else None,
        )

        for i in range(args.num_rollouts):
            rollout_node = mcts_searcher.do_rollout(root_node, i)

        all_solution_nodes = find_all_solution_nodes(root_node)

        task_result_path = os.path.join(
            args.gene_result, f"Task_id_{task_id}_all_solutions.jsonl"
        )
        all_solution_nodes = [
            {
                "trace": node.solution_trace,
                "rollout_id": node.rollout_id,
                "action_seq": find_action_sequence(node),
            }
            for node in all_solution_nodes
        ]
        write_jsonl(task_result_path, all_solution_nodes)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--num_rollouts", type=int, default=15)
    parser.add_argument("--max_depth_allowed", type=int, default=8)
    parser.add_argument("--mcts_exploration_weight", type=float, default=2.0)
    parser.add_argument(
        "--mcts_weight_scheduler", choices=["exp", "lin", "const"], default="const"
    )
    parser.add_argument("--mcts_num_last_votes", type=int, default=32)
    parser.add_argument("--save_tree", action="store_true")
    parser.add_argument("--num_ost_steps", type=int, default=3)
    parser.add_argument("--result_iteration", type=int, required=True)
    parser.add_argument("--use_complexity_reward", action="store_true")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--k", type=int)
    parser.add_argument("--use_action_reward", action="store_true")
    parser.add_argument("--random_choice_prob", type=float, default=0)

    parser.add_argument("--api", type=str, required=True)
    parser.add_argument("--model_ckpt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=1024, help="max_tokens")
    parser.add_argument("--temperature", type=float, default=0.6, help="temperature")
    parser.add_argument("--top_k", type=int, default=20, help="top_k")
    parser.add_argument("--top_p", type=float, default=0.95, help="top_p")
    parser.add_argument("--num_beams", type=int, default=1, help="num_beams")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)

    parser.add_argument("--dataset_name", required=True, type=str)

    parser.add_argument("--gene_result", type=str, default="gene_result")
    parser.add_argument("--eval_result", type=str, default="eval_result")

    parser.add_argument(
        "--lang",
        type=str,
        choices=["py", "java", "cpp", "go", "js"],
    )
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    args = post_process_args(args)
    main(args)
