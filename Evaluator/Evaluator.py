from typing import List, Tuple
from collections import defaultdict
import random

from utils import *


class Evaluator:
    def __init__(self) -> None:
        pass

    def find_most_confident_answer(self, completions: List[str]):
        """Returns the most confident answer, its completion, its id in the input list, and its confidence."""
        if completions is None or len(completions) == 0:
            return None, None, None, None

        answer2completions = defaultdict(list)
        answer2count = defaultdict(int)
        for c in completions:
            answer = c
            if answer not in answer2count:
                answer2count[answer] = 0
            answer2completions[answer].append(c)
        for c in completions:
            model_answer = c
            for existing_answer in answer2count.keys():
                if self.check_answers_equiv(model_answer, existing_answer):
                    answer2count[existing_answer] += 1
        assert len(answer2count.keys()) > 0, "There are no valid completions."
        sum_num = 0
        for answer in answer2count.keys():
            sum_num += answer2count[answer]
        most_confident_answer = max(answer2count.keys(), key=lambda x: answer2count[x])
        assert (
            len(answer2completions[most_confident_answer]) > 0
        ), "There are no completions for the most confident answer."
        confidence = answer2count[most_confident_answer] / sum_num
        assert confidence > 0
        return (
            most_confident_answer,
            answer2completions[most_confident_answer][0],
            confidence, 
        )

    def stochastic_select_answer(
        self, completion2score, answer2completions, completions
    ):
        answer2score = {}
        answer_counts = {}
        for completion, score in completion2score.items():
            answer = completion
            if answer in answer2score:
                answer2score[answer] += score
                answer_counts[answer] += 1
            else:
                answer2score[answer] = score
                answer_counts[answer] = 1

        for answer in answer2score:
            answer2score[answer] /= answer_counts[answer]

        top_answers = sorted(answer2score.items(), key=lambda x: x[1], reverse=True)[:1]
        answers, scores = zip(*top_answers)
        total_score = sum(scores)
        try:
            probabilities = [score / total_score for score in scores]
            selected_answer = random.choices(answers, weights=probabilities, k=1)[0]
        except:
            selected_answer = random.choices(answers, k=1)[0]

        most_confident_completion = answer2completions[selected_answer][0]
        completion_index = completions.index(most_confident_completion)
        confidence = answer2score[selected_answer]

        return selected_answer, most_confident_completion, completion_index, confidence

    def stochastic_calculate_completion_scores(self, answer2completions):
        completion2count = {}
        for answer, comps in answer2completions.items():
            count = len(comps)
            for comp in comps:
                completion2count[comp] = count

        completion2score = {}
        for idx, comp in enumerate(completion2count.keys()):
            weight = 1
            score = weight * completion2count[comp]
            completion2score[comp] = score
        return completion2score

    def stochastic_select_response(self, completion2score, completions):
        sorted_completions = sorted(
            completion2score.items(), key=lambda x: x[1], reverse=True
        )[:1]
        completions, scores = zip(*sorted_completions)
        total_score = sum(scores)
        try:
            probabilities = [score / total_score for score in scores]
            sampled_completion = random.choices(
                completions, weights=probabilities, k=1
            )[0]
        except:
            sampled_completion = random.choices(completions, k=1)[0]
        confidence = completion2score[sampled_completion]
        most_confident_answer = sampled_completion
        id_of_most_confident = completions.index(sampled_completion)
        return (
            most_confident_answer,
            sampled_completion,
            id_of_most_confident,
            confidence,
        )

    def stochastic_find_most_confident_answer(
        self,
        completions: List[str],
    ):

        if not completions or len(completions) == 0:
            return None, None, None, None

        answer2completions = defaultdict(list)
        for idx, comp in enumerate(completions):
            try:
                answer = comp
                answer2completions[answer].append(comp)
            except:
                continue

        if not answer2completions:
            return None, None, None, None

        completion2score = self.stochastic_calculate_completion_scores(
            answer2completions
        )

        most_confident_answer, sampled_completion, id_of_most_confident, confidence = (
            self.stochastic_select_response(completion2score, completions)
        )
        return (
            most_confident_answer,
            sampled_completion,
            id_of_most_confident,
            confidence,
        )

    def check_answers_equiv(self, answer_a: str, answer_b: str):
        return answer_a == answer_b

    def check_correctness(self, code: str, dataset_name: str, test_list: List[str]):
        raise NotImplementedError


class PythonEvaluator(Evaluator):
    def __init__(
        self,
    ):
        from Executor.Pyexecutor import Pyexecutor

        self.executor = Pyexecutor()
        super().__init__()

    def check_correctness(
        self, code: str, dataset_name: str, test_list, entrypoint: str, **kwargs
    ):
        return self.executor.check_correctness(
            code, dataset_name, test_list, entrypoint
        )