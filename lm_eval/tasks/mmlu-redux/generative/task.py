"""MMLU-Redux task helpers."""

from __future__ import annotations

import datasets

from lm_eval.api.task import ConfigurableTask


MMLU_FEWSHOT_DATASET = "cais/mmlu"
MMLU_FEWSHOT_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"


class MMLURedux(ConfigurableTask):
    """Use the original MMLU dev split for leakage-free demonstrations."""

    def __init__(self, *args, config=None, **kwargs):
        config = dict(config or {})
        config.pop("class", None)
        super().__init__(*args, config=config, **kwargs)

    def fewshot_docs(self):
        return datasets.load_dataset(
            MMLU_FEWSHOT_DATASET,
            self.config.dataset_name,
            split="dev",
            revision=MMLU_FEWSHOT_REVISION,
        )
