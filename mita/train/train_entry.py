r"""Training entry shim: swaps build_dataloaders' unpicklable local lambda length_fn for a
module-level one (Windows spawn pickles the dataset into workers), then runs the upstream
train CLI. Launch with ``-m mita.train.train_entry`` from the project root (read-only vendor).
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

import omnivoice.training.builder as builder
from omnivoice.data.batching import StreamLengthGroupDataset


def _length_fn(sample):
    return sample["length"]


class _PicklableStreamLengthGroupDataset(StreamLengthGroupDataset):
    """Drop-in replacement that swaps a local (unpicklable) ``length_fn`` for ``_length_fn``."""

    def __init__(self, *args, **kwargs):
        lf = kwargs.get("length_fn")
        if lf is not None and "<locals>" in getattr(lf, "__qualname__", ""):
            kwargs["length_fn"] = _length_fn
            print(
                "[train_entry] replaced build_dataloaders' local lambda length_fn "
                "with module-level _length_fn: Windows spawn workers pickle the "
                "dataset, and a local lambda is not picklable"
            )
        super().__init__(*args, **kwargs)


# build_dataloaders resolves this name on the builder module at call time, so the attribute patch is what takes effect.
builder.StreamLengthGroupDataset = _PicklableStreamLengthGroupDataset


def main():
    from omnivoice.cli.train import main as train_main

    train_main()


# Mandatory for spawn: workers re-import this module as __mp_main__ to unpickle; without the guard
# they would recurse into main().
if __name__ == "__main__":
    main()
