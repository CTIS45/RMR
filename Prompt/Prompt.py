from typing import List, Dict




class Prompt:
    def __init__(self, api: str, lang: str):
        self.api = api
        self.lang = lang

    def get_direct_answer_prompt(
        self,
        question: str,
        reasoning_steps: str,
        *args,
        **kwargs,
    ) -> str:
        return getattr(self, f"{self.api}_{self.lang}_direct_answer_prompt")(
            question,
            reasoning_steps,
            *args,
            **kwargs,
        )
        pass

    def get_rephrase_prompt(
        self,
        question: str,
        *args,
        **kwargs,
    ) -> str:
        return getattr(self, f"{self.api}_{self.lang}_rephrase_prompt")(
            question, *args, **kwargs
        )
        pass

    def get_ost_prompt(
        self,
        question: str,
        previous_steps: str,
        *args,
        **kwargs,
    ) -> str:
        return getattr(self, f"{self.api}_{self.lang}_ost_prompt")(
            question, previous_steps, *args, **kwargs
        )

    def get_remain_steps_prompt(
        self,
        question: str,
        previous_steps: str,
        *args,
        **kwargs,
    ) -> str:
        return getattr(self, f"{self.api}_{self.lang}_remain_steps_prompt")(
            question, previous_steps, *args, **kwargs
        )

    def get_cpd_prompt(
        self,
        question: str,
        previous_steps: str,
        *args,
        **kwargs,
    ) -> str:
        return getattr(self, f"{self.api}_{self.lang}_cpd_prompt")(
            question,
            previous_steps,
            *args,
            **kwargs,
        )

    def vllm_py_direct_answer_prompt(
        self, question: str, reasoning_steps: str, type: str, ds_name: str
    ) -> str:
        if "apps" in ds_name.lower():
            if type == "cpd":
                p = globals().get(
                    f"{self.api}_{self.lang}_cpd_final_answer_apps_prompt"
                )
                prompt = p.format(
                    question=question.strip(), previous_steps=reasoning_steps.strip()
                )
            elif type == "reasoning":
                p = globals().get(f"{self.api}_{self.lang}_direct_answer_apps_prompt")
                prompt = p.format(
                    question=question.strip(), previous_steps=reasoning_steps.strip()
                )
            elif type == "none":
                p = globals().get(
                    f"{self.api}_{self.lang}_direct_answer_no_hints_apps_prompt"
                )
                prompt = p.format(question=question.strip())
            else:
                raise NotImplementedError(f"Unknown direct answer type, {type}")
        else:
            if type == "cpd":
                p = globals().get(f"{self.api}_{self.lang}_cpd_final_answer_prompt")
                prompt = p.format(
                    question=question.strip(), previous_steps=reasoning_steps.strip()
                )
            elif type == "reasoning":
                p = globals().get(f"{self.api}_{self.lang}_direct_answer_prompt")
                prompt = p.format(
                    question=question.strip(), previous_steps=reasoning_steps.strip()
                )
            elif type == "none":
                p = globals().get(
                    f"{self.api}_{self.lang}_direct_answer_no_hints_prompt"
                )
                prompt = p.format(question=question.strip())
            else:
                raise NotImplementedError(f"Unknown direct answer type, {type}")
        return prompt

    def vllm_py_ost_prompt(
        self, question: str, previous_steps: str, ds_name: str
    ) -> str:
        if "apps" in ds_name.lower():
            p = globals().get(f"{self.api}_{self.lang}_reasoning_apps_prompt")
        else:
            p = globals().get(f"{self.api}_{self.lang}_reasoning_prompt")

        prompt = p.format(
            question=question.strip(), previous_steps=previous_steps.strip()
        )
        return prompt

    def vllm_py_remain_steps_prompt(
        self, question: str, previous_steps: str, ds_name: str
    ) -> str:
        if "apps" in ds_name.lower():
            p = globals().get(f"{self.api}_{self.lang}_remain_steps_apps_prompt")
        else:
            p = globals().get(f"{self.api}_{self.lang}_remain_steps_prompt")
        prompt = p.format(
            question=question.strip(), previous_steps=previous_steps.strip()
        )
        return prompt

    def vllm_py_cpd_prompt(
        self, question: str, previous_steps: str, next_cpd_id: int, ds_name: str
    ) -> str:
        paradim = [
            "1. Input Analysis:",
            "2. Output Definition:",
            "3. Function Decomposition:",
            "4. Boundary Conditions:",
        ]

        if "apps" in ds_name.lower():
            p = globals().get(f"{self.api}_{self.lang}_cpd_apps_prompt")
        else:
            p = globals().get(f"{self.api}_{self.lang}_cpd_prompt")

        prompt = p.format(
            question=question.strip(),
            previous_steps=previous_steps.strip() + "\n" + paradim[next_cpd_id - 1],
        )
        return prompt

    def vllm_py_rephrase_prompt(self, question: str, ds_name: str) -> str:
        if "apps" in ds_name.lower():
            p = globals().get(f"{self.api}_{self.lang}_rephrase_apps_prompt")
        else:
            p = globals().get(f"{self.api}_{self.lang}_rephrase_prompt")

        prompt = p.format(question=question.strip())
        return prompt