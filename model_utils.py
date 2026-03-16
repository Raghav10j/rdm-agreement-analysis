import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


PYTHIA_MODELS = [
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
]


# checkpoints we want to evaluate
PYTHIA_CHECKPOINTS = [
    "step0",
    "step1000",
    "step5000",
    "step10000",
    "step50000",
    "step143000",   # final checkpoint
]


def load_pythia(model_name, checkpoint=None):
    """
    Load a Pythia model and tokenizer.

    Args:
        model_name: string
        checkpoint: string like 'step10000'

    Returns:
        model, tokenizer
    """

    revision = checkpoint if checkpoint else None

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        output_hidden_states=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


def get_all_model_configs():
    """
    Returns list of (model_name, checkpoint)
    """

    configs = []

    for model in PYTHIA_MODELS:
        for ckpt in PYTHIA_CHECKPOINTS:
            configs.append((model, ckpt))

    return configs