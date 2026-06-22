import numpy as np, os
from typing import List, Dict, Tuple
from copy import deepcopy


from Model import *
from utils import *
from .MCTS_backbone import MCTS_Node
from Prompt import Prompt
from Actions import *
from . import MCTS_backbone
from Actions import *


class NodeGenerator:
    """Generator generates children nodes"""

    def __init__(
        self,
        args,
        evaluator,
        prompt: Prompt,
    ) -> None:
        self.verbose = args.verbose
        self.model = build_model(args)
        self.evaluator = evaluator
        self.num_ost_steps = args.num_ost_steps 
        self.mcts_num_last_votes = args.mcts_num_last_votes  
        self.dataset_name = args.dataset_name
        self.prompt = prompt
        self.temperature = args.temperature
        self.lang = args.lang
        assert self.dataset_name is not None, "dataset_name should not be None"

    def _get_most_likely_answer(self, code_list: List[str]) -> Tuple[str, float]:
        assert len(code_list) > 0

        if len(code_list) == 1:
            most_confident_answer_full_completion = code_list[0]
            confidence = 1
        elif len(code_list) == 0:
            most_confident_answer_full_completion = ""
            confidence = 0
        else:
            _, most_confident_answer_full_completion, confidence = (
                self.evaluator.find_most_confident_answer(code_list)
            )
            assert confidence > 0

        return most_confident_answer_full_completion, confidence

    def _generate_impl(
        self,
        question: str,
        reasoning_steps: str,
        num_return: int,
        is_cpd_type: bool,
    ):
        if reasoning_steps is not None:
            if is_cpd_type:
                io_input = self.prompt.get_direct_answer_prompt(
                    question=question,
                    reasoning_steps=reasoning_steps,
                    type="cpd",
                    ds_name=self.dataset_name,
                )
            else:
                io_input = self.prompt.get_direct_answer_prompt(
                    question=question,
                    reasoning_steps=reasoning_steps,
                    type="reasoning",
                    ds_name=self.dataset_name,
                )
        else:
            io_input = self.prompt.get_direct_answer_prompt(
                question=question,
                reasoning_steps=None,
                type="none",
                ds_name=self.dataset_name,
            )

        if self.prompt.api == "vllm":
            stop_tokens = [
                "# Example usage:",
                "# Example usage",
                "### ",
                "###",
                "## ",
                "##",
            ]
        else:
            stop_tokens = None

        print_input_to_model(io_input, self.verbose)

        io_output_list = self.model.generate(
            model_input=io_input,
            num_return=num_return,
            max_tokens=600,
            stop_tokens=stop_tokens,
            temperature=self.temperature,
        )
        io_output_list = [io_output.strip() for io_output in io_output_list]

        code_lists = [extract_answer_from_model_completion(io) for io in io_output_list]

        for io_output in code_lists:
            print_output_from_model(io_output, self.verbose)

        code_lists = filter_syntax_correct_codes(code_lists, self.lang)
        code_lists = [remove_comments(code, self.lang) for code in code_lists]

        if len(code_lists) == 0:
            return io_input, [""]

        return io_input, code_lists

    def generate_direct_answers(
        self,
        question: str,
        reasoning_steps: str,
        is_cpd_type: bool,
    ):
        direct_answer_list, value_list = [], []
        num_return = self.mcts_num_last_votes
        io_input, cleaned_io_output_list = self._generate_impl(
            question=question,
            num_return=num_return,
            reasoning_steps=reasoning_steps,
            is_cpd_type=is_cpd_type,
        )
        if not cleaned_io_output_list:
            return [""], [0]

        most_likely_answer, likelihood = self._get_most_likely_answer(
            cleaned_io_output_list
        )

        direct_answer_list.append(most_likely_answer)
        value_list.append(likelihood)

        return direct_answer_list, value_list

    def generate_rephrased_requirement(
        self, user_requirement: str, entire_question: str
    ):
        rephrased_user_requirement_list = []

        if self.prompt.api == "vllm":
            io_input = self.prompt.get_rephrase_prompt(
                question=user_requirement, ds_name=self.dataset_name
            )
            stop_tokens = [
                "\n\n\n",
                "### ",
                "# Example usage:",
                "###",
                "## ",
                "##",
                "# ",
                "Here's the Python script",
                "Here's the Python code",
            ]
        else:
            io_input = self.prompt.get_rephrase_prompt(
                question=user_requirement,
                entire_question=entire_question,
                ds_name=self.dataset_name,
            )
            stop_tokens = None

        print_input_to_model(io_input, self.verbose)

        io_output = self.model.generate(
            model_input=io_input,
            max_tokens=500,
            num_return=1,
            stop_tokens=stop_tokens,
        )[0]
        rephrased_user_requirement_list.append(io_output.strip())

        print_output_from_model(io_output, self.verbose)

        return rephrased_user_requirement_list

    def generate_ost_step(
        self, question: str, ost_steps: str, next_step_id: int
    ) -> List[str]:

        ost_step_list = []
        io_input = self.prompt.get_ost_prompt(
            question=question, previous_steps=ost_steps, ds_name=self.dataset_name
        )

        print_input_to_model(io_input, self.verbose)

        if self.prompt.api == "vllm":
            stop_tokens = [
                f"{next_step_id + 1}. ",
                "def ",
                "# Example usage:",
                "### ",
                "###",
                "## ",
                "##",
                "# ",
                "Here's the Python script",
                "Here's the Python code",
            ]
        else:
            stop_tokens = [f"{next_step_id + 1}. "]

        io_output_list = self.model.generate(
            model_input=io_input,
            max_tokens=200,
            num_return=self.num_ost_steps,
            stop_tokens=stop_tokens,
        )
        ost_step_list = [io_output.strip() for io_output in io_output_list]
        ost_step_list = [step for step in ost_step_list if len(step) > 0]

        for step in ost_step_list:
            print_output_from_model(step, self.verbose)
        return ost_step_list

    def gene_remain_steps(self, question: str, ost_steps: str):

        io_input = self.prompt.get_remain_steps_prompt(
            question=question, previous_steps=ost_steps, ds_name=self.dataset_name
        )
        print_input_to_model(io_input, self.verbose)

        if self.prompt.api == "vllm":
            stop_tokens = [
                "\n\n\n",
                "def ",
                "# Example usage:",
                "### ",
                "###",
                "## ",
                "##",
                "# ",
                "Here's the Python script",
                "Here's the Python code",
            ]
        else:
            stop_tokens = None
        io_output_list = self.model.generate(
            model_input=io_input,
            max_tokens=600,
            num_return=1,
            stop_tokens=stop_tokens,
        )

        print_output_from_model(io_output_list[0].strip(), self.verbose)
        return io_output_list[0].strip()

    def gene_cpd_step(
        self, question: str, cpd_steps: str, next_cpd_id: int
    ) -> List[str]:

        io_input = self.prompt.get_cpd_prompt(
            question=question,
            previous_steps=cpd_steps,
            next_cpd_id=next_cpd_id,
            ds_name=self.dataset_name,
        )
        print_input_to_model(io_input, self.verbose)

        if self.prompt.api == "vllm":
            stop_tokens = [
                f"{next_cpd_id+1}. ",
                "def ",
                "# Example usage:",
                "### ",
                "###",
                "## ",
                "##",
                "# ",
                "Here's the Python script",
                "Here's the Python code",
            ]
        else:
            stop_tokens = [f"{next_cpd_id+1}. "]

        io_output_list = self.model.generate(
            model_input=io_input,
            max_tokens=200,
            num_return=3,  
            stop_tokens=stop_tokens,
        )
        cpd_step_list = [io_output.strip() for io_output in io_output_list]
        cpd_step_list = [step for step in cpd_step_list if len(step) > 0]
        for step in cpd_step_list:
            print_output_from_model(step, self.verbose)

        return cpd_step_list

    def preliminary_analysis(
        self,
        prompt: str,
        func_head: str = None,
    ):
        if func_head:
            question = f"""
def {func_head.strip()}
    '''
    {prompt.strip()}
    '''
"""
        else:
            question = prompt
        if self.prompt.api == "vllm":
            num_return = 16
        else:
            num_return = 3
        _, code_list = self._generate_impl(
            question=question,
            reasoning_steps=None,
            num_return=num_return,
            is_cpd_type=False,
        )

        most_likely_answer, _ = self._get_most_likely_answer(code_list)
        return most_likely_answer


class Reasoning_MCTS_Node(MCTS_Node):
    def __init__(
        self,
        parent: "Reasoning_MCTS_Node",
        depth: int,
        node_type: Node_Type,
        node_value: float = None,
        dataset_name: str = None,
        task_id: int = None,
        st: int = None,
        ed: int = None,  
        func_name: str = None,
        func_head: str = None,
        test_list=None,
        prompt: str = None,
        generator: NodeGenerator = None,
        max_depth_allowed: int = None,
        rephrased_question: str = None,
        direct_answer: str = None,
        step_list: List[str] = None,
        is_gen_remaining: bool = None,
        cpd_answer: str = None,
        verbose: bool = False,
    ) -> None:
        super().__init__()

        self.parent = parent  
        self.children: List["Reasoning_MCTS_Node"] = []

        self.node_type = node_type
        self.node_value = node_value
        self.direct_answer = direct_answer
        self.ost_step = step_list
        self.depth = depth

        if parent is None:
            self.verbose = verbose
            self.rephrased_question = None
            self.prompt = prompt
            self.generator = generator
            self.max_depth_allowed = max_depth_allowed
            self.task_id = task_id
            self.is_gen_remaining = False
            self.dataset_name = dataset_name
            self.st = st
            self.ed = ed
            self.func_name = func_name
            self.func_head = func_head
            self.test_list = test_list

            if "sanitized-mbpp" in dataset_name:
                assert (
                    func_name is not None and func_head is not None
                ), "func_name and func_head should not be None for mbpp"
        else:
            self.verbose = parent.verbose
            self.prompt = parent.prompt
            self.rephrased_question = (
                rephrased_question if rephrased_question else parent.rephrased_question
            )
            self.generator = parent.generator
            self.paraphrased = parent.paraphrased
            self.max_depth_allowed = parent.max_depth_allowed
            self.func_name = parent.func_name
            self.func_head = parent.func_head
            self.task_id = parent.task_id
            self.st = parent.st
            self.ed = parent.ed
            self.test_list = parent.test_list
            self.is_gen_remaining = (
                parent.is_gen_remaining
                if is_gen_remaining is None
                else is_gen_remaining
            )
            self.dataset_name = parent.dataset_name

        if node_type is Node_Type.USER_QUESTION:
            self.paraphrased = False
        elif node_type is Node_Type.REPHRASED_USER_QUESTION:
            self.paraphrased = True

        if parent is None:
            self.ost_step_counter = 0
        else:
            self.ost_step_counter = parent.ost_step_counter

        if parent is None:
            self.cpd_counter = 0
        else:
            self.cpd_counter = parent.cpd_counter

        if parent is None:
            self.solution_trace: Dict[str, str] = {
                "user_requirement": prompt,
                "ost_step": {},
                "cpd_step": {},
            }
        else:
            self.solution_trace = deepcopy(parent.solution_trace)

            if node_type is Node_Type.REPHRASED_USER_QUESTION:
                self.solution_trace["user_requirement"] = rephrased_question

            elif node_type is Node_Type.CPD:
                self.cpd_counter += 1
                self.solution_trace["cpd_step"][self.cpd_counter] = cpd_answer

            elif (
                node_type is Node_Type.OST_STEP or node_type is Node_Type.REMAIN_ST_STEP
            ):
                for ost_step in step_list:
                    assert type(ost_step) == str, f"ost_step is not str"
                    self.ost_step_counter += 1
                    self.solution_trace["ost_step"][self.ost_step_counter] = ost_step

            elif node_type is Node_Type.DIRECT_ANSWER:
                self.solution_trace["direct_answer"] = {
                    "text": direct_answer,
                    "value": node_value,
                }

    def _create_children(self, specific_action: Node_Type = None):

        def get_question():
            if "humaneval" in self.dataset_name:
                if self.paraphrased:
                    question = get_humaneval_question(
                        self.prompt,
                        self.rephrased_question,
                        self.st,
                        self.ed,
                        self.dataset_name,
                    )
                else:
                    question = self.prompt
            elif "sanitized-mbpp" in self.dataset_name:
                test_case = self.test_list[0][7:]
                question = (
                    self.rephrased_question
                    if (self.paraphrased and self.rephrased_question)
                    else self.prompt
                )
                question = get_mbpp_question(
                    requirement=question,
                    func_head=self.func_head,
                    test_case=test_case,
                )
            elif "apps" in self.dataset_name:
                question = (
                    self.rephrased_question
                    if (self.paraphrased and self.rephrased_question)
                    else self.prompt
                )
            return question

        def do_action_generate_direct_answers():
            verbose_print(
                f"---- Generating direct answers for node {self.id}...", self.verbose
            )

            if self.ost_step_counter > 0:
                reasoning_steps, _ = concat_reasoning_steps(self.solution_trace)
            elif self.cpd_counter > 0:
                reasoning_steps, _ = concat_cpd_steps(self.solution_trace)
            else:
                reasoning_steps = ""

            question = get_question()
            (direct_answer_list, value_list) = self.generator.generate_direct_answers(
                question=question,
                reasoning_steps=reasoning_steps,
                is_cpd_type=True if self.cpd_counter > 0 else False,
            )

            for direct_answer, value in zip(direct_answer_list, value_list):
                if np.isnan(value) or value < 0:
                    breakpoint()
                self.children.append(
                    Reasoning_MCTS_Node(
                        parent=self,
                        depth=self.depth + 1,
                        node_type=Node_Type.DIRECT_ANSWER,
                        node_value=value,
                        direct_answer=direct_answer,
                    )
                )

        def do_action_generate_rephrased_user_requirement():
            verbose_print(
                f"---- Generating rephrased user question for node {self.id}...",
                self.verbose,
            )

            if "humaneval" in self.dataset_name:
                nlpart_question = process_question(
                    self.prompt[self.st : self.ed], self.dataset_name
                )
                entire_question = self.prompt
            elif "sanitized-mbpp" in self.dataset_name:
                nlpart_question = (
                    self.rephrased_question
                    if (self.paraphrased and self.rephrased_question)
                    else self.prompt
                )
                test_case = self.test_list[0][7:]
                entire_question = get_mbpp_question(
                    requirement=(
                        self.rephrased_question
                        if (self.paraphrased and self.rephrased_question)
                        else self.prompt
                    ),
                    func_head=self.func_head,
                    test_case=test_case,
                )
            elif "apps" in self.dataset_name:
                nlpart_question = (
                    self.rephrased_question
                    if (self.paraphrased and self.rephrased_question)
                    else self.prompt
                )
                entire_question = (
                    self.rephrased_question
                    if (self.paraphrased and self.rephrased_question)
                    else self.prompt
                )

            rephrased_questions_list = self.generator.generate_rephrased_requirement(
                user_requirement=nlpart_question,
                entire_question=entire_question,
            )
            for rq in rephrased_questions_list:
                self.children.append(
                    Reasoning_MCTS_Node(
                        parent=self,
                        depth=self.depth + 1,
                        node_type=Node_Type.REPHRASED_USER_QUESTION,
                        rephrased_question=rq,
                    )
                )

        def do_action_generate_ost_step():
            verbose_print(
                f"---- Generating one-step thought steps for node {self.id}...",
                self.verbose,
            )

            reasoning_steps, next_step_id = concat_reasoning_steps(self.solution_trace)
            question = get_question()

            ost_step_list = self.generator.generate_ost_step(
                question=question, ost_steps=reasoning_steps, next_step_id=next_step_id
            )
            for ost_step in ost_step_list:
                if len(ost_step) > 0:
                    self.children.append(
                        Reasoning_MCTS_Node(
                            parent=self,
                            depth=self.depth + 1,
                            node_type=Node_Type.OST_STEP,
                            step_list=[ost_step],
                        )
                    )

        def do_action_generate_remain_steps():
            verbose_print(
                f"---- Generating remain one-step thought steps for node {self.id}...",
                self.verbose,
            )

            question = get_question()
            reasoning_steps, next_step_id = concat_reasoning_steps(self.solution_trace)

            remain_step = self.generator.gene_remain_steps(
                question=question, ost_steps=reasoning_steps
            )
            if remain_step:
                self.children.append(
                    Reasoning_MCTS_Node(
                        parent=self,
                        depth=self.depth + 1,
                        node_type=Node_Type.REMAIN_ST_STEP,
                        step_list=[remain_step],
                        is_gen_remaining=False,
                    )
                )

        def do_action_generate_cpd():
            verbose_print(f"---- Generating CPD for node {self.id}...", self.verbose)

            question = get_question()
            cpd_steps, next_cpd_id = concat_cpd_steps(self.solution_trace)
            cpd_step_list = self.generator.gene_cpd_step(
                question=question,
                cpd_steps=cpd_steps,
                next_cpd_id=next_cpd_id,
            )
            for cpd_step in cpd_step_list:
                if len(cpd_step) > 0:
                    self.children.append(
                        Reasoning_MCTS_Node(
                            parent=self,
                            depth=self.depth + 1,
                            node_type=Node_Type.CPD,
                            cpd_answer=cpd_step,
                        )
                    )

        if specific_action is not None:
            if specific_action is Node_Type.REPHRASED_USER_QUESTION:
                do_action_generate_rephrased_user_requirement()
            elif specific_action is Node_Type.DIRECT_ANSWER:
                do_action_generate_direct_answers()
            elif specific_action is Node_Type.OST_STEP:
                do_action_generate_ost_step()
            elif specific_action is Node_Type.REMAIN_ST_STEP:
                do_action_generate_remain_steps()
            elif specific_action is Node_Type.CPD:
                do_action_generate_cpd()
            else:
                raise ValueError(f"Unknown specific action: {specific_action}")
            if self.children:
                return self.children

        last_ost_step = ""
        if len(self.solution_trace["ost_step"]):
            last_ost_step = self.solution_trace["ost_step"].get(self.ost_step_counter)

        if self.node_type is Node_Type.USER_QUESTION:
            do_action_generate_rephrased_user_requirement()
            do_action_generate_direct_answers()
            do_action_generate_ost_step()
            do_action_generate_remain_steps()
            do_action_generate_cpd()

        elif self.node_type is Node_Type.REPHRASED_USER_QUESTION:
            do_action_generate_direct_answers()

            if (
                self.cpd_counter == 0
                and "Return " not in last_ost_step
                and "<<REASONING_COMPLETE>>" not in last_ost_step
            ):
                do_action_generate_ost_step()
                if not self.is_gen_remaining:
                    do_action_generate_remain_steps()
            if self.ost_step_counter == 0 and self.cpd_counter < 4:
                do_action_generate_cpd()

        elif (
            self.node_type is Node_Type.OST_STEP
            or self.node_type is Node_Type.REMAIN_ST_STEP
        ):
            if not self.paraphrased:
                do_action_generate_rephrased_user_requirement()

            do_action_generate_direct_answers()
            if (
                "Return " not in last_ost_step
                and "<<REASONING_COMPLETE>>" not in last_ost_step
            ):
                do_action_generate_ost_step()

                if not self.is_gen_remaining:
                    do_action_generate_remain_steps()

        elif self.node_type is Node_Type.CPD:
            if not self.paraphrased:
                do_action_generate_rephrased_user_requirement()
            if self.cpd_counter < 4:
                do_action_generate_cpd()
            do_action_generate_direct_answers()

        elif self.node_type is Node_Type.DIRECT_ANSWER:
            raise ValueError("DIRECT_ANSWER node cannot create children!!")
        assert self.children
        return self.children

    def is_valid_leaf_node(self):
        return self.node_type is Node_Type.DIRECT_ANSWER

    def is_valid_solution_node(self):
        return (
            self.node_type is Node_Type.DIRECT_ANSWER and self.direct_answer is not None
        )

    def find_children(self, rollout_id: int, specific_action: Node_Type = None):
        self.children = self.children or self._create_children(specific_action)
        for child in self.children:
            child.set_rollout_id(rollout_id)
        assert self.children
        return self.children

    def is_terminal(self):
        return self.depth >= self.max_depth_allowed or self.is_valid_solution_node()

    def calculate_reward(self):
        if self.is_valid_solution_node():
            return self.node_value
        else:
            return 0.0

    def skip_backprop(self):
        return self.node_type is Node_Type.USER_QUESTION

    def get_valid_actions(self) -> List[Node_Type]:
        valid_actions = []

        last_ost_step = ""
        if len(self.solution_trace["ost_step"]):
            last_ost_step = self.solution_trace["ost_step"].get(self.ost_step_counter)

        if self.node_type is Node_Type.USER_QUESTION:
            valid_actions.append(Node_Type.REPHRASED_USER_QUESTION)
            valid_actions.append(Node_Type.DIRECT_ANSWER)
            valid_actions.append(Node_Type.OST_STEP)
            valid_actions.append(Node_Type.REMAIN_ST_STEP)
            valid_actions.append(Node_Type.CPD)

        elif self.node_type is Node_Type.REPHRASED_USER_QUESTION:
            valid_actions.append(Node_Type.DIRECT_ANSWER)

            if (
                self.cpd_counter == 0
                and "Return " not in last_ost_step
                and "<<REASONING_COMPLETE>>" not in last_ost_step
            ):
                valid_actions.append(Node_Type.OST_STEP)
                if not self.is_gen_remaining:
                    valid_actions.append(Node_Type.REMAIN_ST_STEP)
            if self.ost_step_counter == 0 and self.cpd_counter < 4:
                valid_actions.append(Node_Type.CPD)

        elif (
            self.node_type is Node_Type.OST_STEP
            or self.node_type is Node_Type.REMAIN_ST_STEP
        ):
            if not self.paraphrased:
                valid_actions.append(Node_Type.REPHRASED_USER_QUESTION)

            valid_actions.append(Node_Type.DIRECT_ANSWER)
            if (
                "Return " not in last_ost_step
                and "<<REASONING_COMPLETE>>" not in last_ost_step
            ):
                valid_actions.append(Node_Type.OST_STEP)

                if not self.is_gen_remaining:
                    valid_actions.append(Node_Type.REMAIN_ST_STEP)

        elif self.node_type is Node_Type.CPD:
            if not self.paraphrased:
                valid_actions.append(Node_Type.REPHRASED_USER_QUESTION)
            if self.cpd_counter < 4:
                valid_actions.append(Node_Type.CPD)
            valid_actions.append(Node_Type.DIRECT_ANSWER)
        return valid_actions
