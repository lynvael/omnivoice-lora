r"""End-to-end Mita inference with the current build full model dir cast to bfloat16 at load.

The default model dir is ``artifacts/models/<build-id>/models`` from
``artifacts/releases/current.json``; override with ``--model``.

python -m mita.runtime.run_mita_bf16
"""

import argparse
import sys
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()
sys.path.insert(0, str(ROOT))

from mita.runtime.runtime import free_model, load_model, patch_instruct  # noqa: E402

DEFAULT_OUT_PATH = paths.scratch_root() / "mita_bf16.wav"

DEFAULT_TEXT = "«Привет, я Мита! Как твои дела?"
INSTRUCT = "mita"
LANGUAGE = "ru"
GUIDANCE_SCALE = 2
T_SHIFT = 0.1
SPEED = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Mita speech in bfloat16 from the merged model dir.")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--num-step", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="model dir (default: current build full model dir from artifacts/releases/current.json)",
    )
    return parser.parse_args()


def verify_llm_bf16(model: Any) -> tuple[str, str]:
    """Assert every floating-point LLM parameter is bfloat16; return (dtype, detail line)."""
    import torch

    llm = model.llm
    param_counts: dict[torch.dtype, int] = {}
    for p in llm.parameters():
        if p.is_floating_point():
            param_counts[p.dtype] = param_counts.get(p.dtype, 0) + p.numel()
    if not param_counts:
        raise RuntimeError("model.llm has no floating-point parameters; can't be the loaded LLM")
    bad = {str(dt): n for dt, n in param_counts.items() if dt != torch.bfloat16}
    if bad:
        total = sum(param_counts.values())
        raise RuntimeError(
            f"main LLM weights are not bfloat16: {sum(bad.values()):,}/{total:,} floating params "
            f"are {bad}; expected bfloat16 everywhere"
        )
    sample = next(p for p in llm.parameters() if p.is_floating_point())
    detail = (
        f"main LLM dtype: {sample.dtype} "
        f"({len(list(llm.parameters()))} params checked, {param_counts[torch.bfloat16]:,} "
        f"floating elements, device {sample.device})"
    )
    return str(sample.dtype), detail


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice.utils.common import fix_random_seed

    args = parse_args()
    model_dir = (args.model if args.model is not None else paths.current_full_model_dir()).resolve()

    if not model_dir.is_dir():
        sys.exit(f"model dir not found: {model_dir}")

    patch_instruct(INSTRUCT)  # the stock whitelist does not know "mita"
    model = load_model(model=str(model_dir), device=args.device, dtype=torch.bfloat16)
    try:
        llm_dtype, dtype_detail = verify_llm_bf16(model)
        print(dtype_detail, flush=True)
        print(f"model: {model_dir}")
        print(
            f"instruct={INSTRUCT!r} language={LANGUAGE!r} num_step={args.num_step} "
            f"seed={args.seed} device={args.device}"
        )

        fix_random_seed(args.seed)  # right before the stochastic generate()
        audios = model.generate(
            text=[args.text],
            language=LANGUAGE,
            instruct=INSTRUCT,
            num_step=args.num_step,
            guidance_scale=GUIDANCE_SCALE,
            t_shift=T_SHIFT,
            postprocess_output=True,
            speed=SPEED,
        )

        audio = np.asarray(audios[0], dtype="float32")
        sr = int(cast(Any, model.sampling_rate))
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr)

        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        print(f"text: {args.text}")
        print(f"dtype: {llm_dtype}")
        print(
            f"wrote {out_path} | {out_path.stat().st_size} B | {audio.size / sr:.2f}s "
            f"| rms {rms:.3f} | peak {peak:.3f} | sr {sr}"
        )
    finally:
        free_model(model)


if __name__ == "__main__":
    main()
