from dataclasses import dataclass

from config import MODEL_NAME, MODEL_REVISION


@dataclass(frozen=True)
class Checkpoint:
    repo: str
    revision: str
    license: str


MODELS = {
    "distilbert": Checkpoint(MODEL_NAME, MODEL_REVISION, "Apache-2.0"),
    "bert": Checkpoint("doyoungkim/bert-base-uncased-finetuned-sst2",
                       "933c9d1b84e42c745ff07c86ff2402cc82ff94a2", "Apache-2.0"),
    "roberta": Checkpoint("JeremiahZ/roberta-base-sst2",
                          "0daa4dc5532d79114a5e76e277d2d921c1bfd9ed", "MIT"),
}
LABELS = ["negative", "positive"]


def checkpoint(model_id):
    if not isinstance(model_id, str) or model_id not in MODELS:
        raise ValueError("Unknown model ID")
    return MODELS[model_id]
