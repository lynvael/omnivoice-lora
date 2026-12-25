"""Model-selection rules shared by generate.py and run_eval.py (stdlib only, no torch).

--model is a standalone merged/compact model dir and never takes an adapter.
--base-model is the model loaded before applying --lora-adapter, so it requires an adapter
and is mutually exclusive with --model. Omitting both keeps the historical default
(MODEL_NAME for adapter/plain runs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

MODEL_NAME = "k2-fsa/OmniVoice"


def resolve_model_ref(ref: str) -> str:
    """Normalize a model reference for metadata: resolved path for an existing local path,
    raw string for an HF repo id / non-existent reference."""
    p = Path(ref)
    return str(p.resolve()) if p.exists() else ref


def validate_model_selection(*, lora_adapter: str | None, model: str | None, base_model: str | None) -> None:
    """Raise ValueError for impossible --lora-adapter/--model/--base-model combinations."""
    if lora_adapter and model:
        raise ValueError(
            "lora_adapter and model are mutually exclusive: --model is a standalone "
            "merged/compact model; use --base-model to select the base for --lora-adapter"
        )
    if base_model and model:
        raise ValueError(
            "base_model and model are mutually exclusive: --base-model is the pre-adapter "
            "base for --lora-adapter; --model is a standalone merged/compact model"
        )
    if base_model and not lora_adapter:
        raise ValueError(
            "base_model requires lora_adapter: --base-model DIR selects the model loaded "
            f"before applying --lora-adapter (default base is {MODEL_NAME})"
        )


class ModelSelectionParser(argparse.ArgumentParser):
    """ArgumentParser that rejects invalid adapter/model/base-model combinations at parse time."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        try:
            validate_model_selection(
                lora_adapter=getattr(ns, "lora_adapter", None),
                model=getattr(ns, "model", None),
                base_model=getattr(ns, "base_model", None),
            )
        except ValueError as e:
            self.error(str(e))
        return ns
