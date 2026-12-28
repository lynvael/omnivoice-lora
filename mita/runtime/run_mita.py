r"""Legacy minimal end-to-end example: speak as Mita with a compact model dir.

This entrypoint is legacy and expected to be broken (it points at the intermediate
``models_compact`` dir, which is deleted after a rebuild); prefer
``mita.runtime.run_mita_bf16``.

    python -m mita.runtime.run_mita
"""

import sys
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()
sys.path.insert(0, str(ROOT))

from mita.runtime.runtime import free_model, load_model, patch_instruct  # noqa: E402

OUT_PATH = paths.scratch_root() / "mita_example.wav"


def legacy_model_dir() -> Path:
    return paths.current_build_root() / "models_compact"

TEXT = "«Привет, я Мита! Как твои дела?"
INSTRUCT = "mita"
LANGUAGE = "ru"
SEED = 1234

NUM_STEP = 32  # eval recipe; 48-64 sounds cleaner but is slower
GUIDANCE_SCALE = 2
T_SHIFT = 0.1


def main() -> None:
    import numpy as np
    import soundfile as sf
    from omnivoice.utils.common import fix_random_seed

    model_dir = legacy_model_dir()
    if not model_dir.is_dir():
        sys.exit(f"model dir not found: {model_dir}")

    patch_instruct(INSTRUCT)  # the stock whitelist does not know "mita"
    model = load_model(model=str(model_dir), device="cuda:0")
    print(f"model: {model_dir}")
    print(f"instruct={INSTRUCT!r} language={LANGUAGE!r} num_step={NUM_STEP}")

    fix_random_seed(SEED)  # right before the stochastic generate()
    audios = model.generate(
        text=[TEXT],
        language=LANGUAGE,
        instruct=INSTRUCT,
        num_step=NUM_STEP,
        guidance_scale=GUIDANCE_SCALE,
        t_shift=T_SHIFT,
        postprocess_output=True,
        speed=0.9,
    )

    audio = np.asarray(audios[0], dtype="float32")
    sr = int(cast(Any, model.sampling_rate))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT_PATH), audio, sr)

    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    print(f"text: {TEXT}")
    print(f"wrote {OUT_PATH} | {audio.size / sr:.2f}s | rms {rms:.3f} | sr {sr}")

    free_model(model)


if __name__ == "__main__":
    main()
