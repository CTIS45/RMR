from typing import List, Dict
from vllm import LLM, SamplingParams

total_tokens = 0


class VllmModel:

    def __init__(self, args):
        self.model = self.load_vLLM_model(
            model_ckpt=args.model_ckpt,
            seed=args.seed,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )


        self.top_p = args.top_p
        self.top_k = args.top_k
        self.temperature = args.temperature

    def load_vLLM_model(
        self,
        model_ckpt,
        seed,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
    ):
        llm = LLM(
            model=model_ckpt,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        return llm

    def generate_with_vLLM_model(
        self,
        input,
        temperature,
        top_p,
        top_k,
        n=1,
        max_tokens=1024,
        logprobs=1,
        stop=[],
    ):
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            n=n,
            logprobs=logprobs,
            max_tokens=max_tokens,
            stop=stop,
        )

        output = self.model.generate(input, sampling_params, use_tqdm=False)
        return output

    def generate(
        self,
        model_input,
        max_tokens: int,
        num_return: int,
        stop_tokens,
        top_p: float = None,
        top_k: float = None,
        temperature: float = None,
    ) -> List[str] | List[List[str]]:
        top_p = top_p if top_p is not None else self.top_p
        top_k = top_k if top_k is not None else self.top_k
        temperature = temperature if temperature is not None else self.temperature

        if isinstance(model_input, str):
            vllm_response = self.generate_with_vLLM_model(
                input=model_input,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                n=num_return,
                max_tokens=max_tokens,
                stop=stop_tokens,
            )
            io_output_list = [o.text for o in vllm_response[0].outputs]
        elif isinstance(model_input, list):
            vllm_response = self.generate_with_vLLM_model(
                input=model_input,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                n=num_return,
                max_tokens=max_tokens,
                stop=stop_tokens,
            )
            io_output_list = [
                [o.text for o in resp_to_single_input.outputs]
                for resp_to_single_input in vllm_response
            ]

        return io_output_list
