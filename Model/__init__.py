from .VllmModel import VllmModel


def build_model(args):
    if args.api == "vllm":
        return VllmModel(args)
    else:
        raise ValueError(f"Unsupported API: {args.api}")
