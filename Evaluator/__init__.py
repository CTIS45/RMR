from .Evaluator import (
    Evaluator,
    PythonEvaluator,
)


def get_evaluator(lang: str) -> Evaluator:
    if lang == "py":
        return PythonEvaluator()
    else:
        raise NotImplementedError(f"Language {lang} is not supported.")
