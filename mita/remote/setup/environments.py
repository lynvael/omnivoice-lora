"""Pinned server environment recipes and deploy verification scripts."""

from __future__ import annotations

from collections.abc import Sequence

from mita.remote import paths
from mita.remote.setup import Action, models, q, ssh_script_argv, sync

PYTORCH_CU128_INDEX = "https://download.pytorch.org/whl/cu128"

# Verified versions from the local vendor venv (Linux reproduction via uv pip install).
VENDOR_PINS: tuple[str, ...] = (
    "torch==2.8.0+cu128",
    "torchaudio==2.8.0+cu128",
    "transformers==5.3.0",
    "tokenizers==0.22.2",
    "accelerate==1.13.0",
    "peft==0.21.3",
    "gradio==6.9.0",
    "pydub==0.25.1",
    "tensorboardX==2.6.4",
    "webdataset==1.0.2",
    "numpy==2.4.3",
    "soundfile==0.13.1",
    "librosa==0.11.0",
    "huggingface-hub==1.7.2",
    "safetensors==0.7.0",
)
VENDOR_S3PRL_PIN = "s3prl==0.4.18"
EVAL_V2_REQUIREMENTS = "requirements/eval_v2.txt"

def _ssh_action(
    host: str, layout: paths.ServerLayout, name: str, body: Sequence[str], detail: str,
    *, offline: bool = True, json_result: bool = False,
) -> Action:
    return Action(name, ssh_script_argv(host, layout, body, offline=offline), detail, json_result=json_result)


def _py_c(python_path: str, code: str) -> str:
    return f"iso {q(python_path)} -c {q(code)}"


def external_snapshot_action(host: str, layout: paths.ServerLayout) -> Action:
    baseline = layout.runtime / "locks" / "external-state.before"
    body = [*sync.external_state_stat_fn(), f"stat_ext > {q(baseline.as_posix())}", 'echo "baseline recorded"']
    detail = "record stat metadata of shared uv/hf external paths (never modified)"
    return _ssh_action(host, layout, "snapshot-external-state", body, detail)


def install_actions(host: str, layout: paths.ServerLayout) -> list[Action]:
    project = q(layout.project.as_posix())
    locks = (layout.runtime / "locks").as_posix()
    vendor_python = q(layout.vendor_python.as_posix())
    eval_python = q(layout.eval_v2_python.as_posix())
    project_python = q(layout.project_python.as_posix())

    def act(name: str, body: Sequence[str], detail: str) -> Action:
        return _ssh_action(host, layout, name, body, detail)

    managed = layout.managed_python.as_posix()
    actions = [
        act(
            "install-managed-python",
            [
                'iso "$UV_BIN" python install 3.12',
                'PY="$(iso "$UV_BIN" python find 3.12)"',
                'case "$PY" in',
                f"  {q(managed)}/*) ;;",
                '  *) echo "managed python escaped runtime dir: $PY"; exit 30 ;;',
                "esac",
                'echo "$PY"',
            ],
            "uv python install 3.12 into .runtime/python (managed, own bin dir)",
        ),
        act(
            "install-vendor-venv",
            [
                f"cd {project}",
                f"if [ ! -x {q(layout.vendor_python.as_posix())} ]; then",
                f"  iso \"$UV_BIN\" venv --python 3.12 {q(layout.vendor_venv.as_posix())}",
                "fi",
                f"iso \"$UV_BIN\" pip install --no-config --python {vendor_python} "
                f"--extra-index-url {q(PYTORCH_CU128_INDEX)} --index-strategy unsafe-best-match "
                + " ".join(q(pin) for pin in VENDOR_PINS),
                f"iso \"$UV_BIN\" pip install --no-config --python {vendor_python} "
                f"--no-deps -e {q(layout.vendor.as_posix())}",
                f"iso \"$UV_BIN\" pip install --no-config --python {vendor_python} "
                f"--no-deps {q(VENDOR_S3PRL_PIN)}",
                'echo "vendor venv installed"',
            ],
            "venv + torch/torchaudio 2.8.0+cu128, transformers 5.3.0, peft, accelerate, "
            "omnivoice editable, s3prl 0.4.18",
        ),
    ]
    vendor_code = (
        "import importlib.metadata as m, torch, torchaudio, accelerate, peft, transformers, omnivoice; "
        "from s3prl.upstream.wavlm.expert import UpstreamExpert; "
        "assert '+cu128' in torch.__version__, 'torch is not cu128: ' + torch.__version__; "
        "assert m.version('transformers') == '5.3.0', m.version('transformers'); "
        "assert torch.cuda.is_available(), 'CUDA is not available'; "
        "x = torch.ones(8, device='cuda'); assert float(x.sum().item()) == 8.0; "
        "print('torch', torch.__version__, '| torchaudio', torchaudio.__version__, "
        "'| transformers', m.version('transformers'), '| peft', m.version('peft'), "
        "'| accelerate', m.version('accelerate'), '| omnivoice', m.version('omnivoice'), "
        "'| s3prl', m.version('s3prl'), '| cuda', torch.cuda.get_device_name(0))"
    )
    vendor_freeze = q(f"{locks}/vendor-freeze.txt")
    actions.append(
        act(
            "verify-vendor-venv",
            [
                f"cd {project}",
                _py_c(layout.vendor_python.as_posix(), vendor_code),
                f"iso \"$UV_BIN\" pip freeze --no-config --python {vendor_python} > {vendor_freeze}",
            ],
            "verify torch cu128 real CUDA op, transformers 5.3.0, s3prl; save freeze",
        )
    )
    actions.append(
        act(
            "install-eval-v2-venv",
            [
                f"cd {project}",
                f"if [ ! -x {q(layout.eval_v2_python.as_posix())} ]; then",
                f"  iso \"$UV_BIN\" venv --python 3.12 {q(layout.eval_v2_venv.as_posix())}",
                "fi",
                f"iso \"$UV_BIN\" pip install --no-config --python {eval_python} "
                f"--extra-index-url {q(PYTORCH_CU128_INDEX)} --index-strategy unsafe-best-match "
                f"-r {q((layout.project / EVAL_V2_REQUIREMENTS).as_posix())}",
                'echo "eval_v2 venv installed"',
            ],
            f"venv + uv pip install -r {EVAL_V2_REQUIREMENTS} (torch cu128 from PyTorch index)",
        )
    )
    eval_code = (
        "import importlib.metadata as m, torch, torchaudio, transformers, s3prl, parselmouth, librosa, omegaconf; "
        "assert '+cu128' in torch.__version__, torch.__version__; "
        "assert m.version('transformers') == '5.3.0', m.version('transformers'); "
        "assert torch.cuda.is_available(), 'CUDA is not available'; "
        "x = torch.ones(8, device='cuda'); assert float(x.sum().item()) == 8.0; "
        "print('torch', torch.__version__, '| torchaudio', torchaudio.__version__, "
        "'| transformers', m.version('transformers'), '| s3prl', m.version('s3prl'), "
        "'| parselmouth', m.version('praat-parselmouth'), '| cuda', torch.cuda.get_device_name(0))"
    )
    eval_freeze = q(f"{locks}/eval_v2-freeze.txt")
    actions.append(
        act(
            "verify-eval-v2-venv",
            [
                f"cd {project}",
                _py_c(layout.eval_v2_python.as_posix(), eval_code),
                f"iso \"$UV_BIN\" pip freeze --no-config --python {eval_python} > {eval_freeze}",
            ],
            "verify eval_v2 torch cu128 real CUDA op, transformers 5.3.0; save freeze",
        )
    )
    actions.append(
        act(
            "install-project-venv",
            [f"cd {project}", 'iso "$UV_BIN" sync --locked --python 3.12', 'echo "project venv synced"'],
            "uv sync --locked in project root (no torch; Linux variant of local setup.sh)",
        )
    )
    project_code = (
        "import importlib.metadata as m, importlib.util; "
        "import faster_whisper, num2words, huggingface_hub, ctranslate2; "
        "assert importlib.util.find_spec('torch') is None, 'torch leaked into project venv'; "
        "print('faster-whisper', m.version('faster-whisper'), '| ctranslate2', m.version('ctranslate2'), "
        "'| huggingface-hub', m.version('huggingface-hub'))"
    )
    project_freeze = q(f"{locks}/project-freeze.txt")
    actions.append(
        act(
            "verify-project-venv",
            [
                f"cd {project}",
                _py_c(layout.project_python.as_posix(), project_code),
                f"iso \"$UV_BIN\" pip freeze --no-config --python {project_python} > {project_freeze}",
            ],
            "verify project venv imports and no torch; save freeze",
        )
    )
    return actions


def hf_actions(
    host: str,
    layout: paths.ServerLayout,
    *,
    include_eval_asr_model: bool = True,
    qwen_required: bool = False,
) -> list[Action]:
    project = q(layout.project.as_posix())
    python = q(layout.project_python.as_posix())
    root = q(layout.root.as_posix())
    dest_model = layout.hf_hub_cache / models.HF_OMNIVOICE_CACHE_NAME
    paths.posix_within(layout.root, dest_model, allow_equal=False)

    def act(name: str, body: Sequence[str], detail: str, **kw) -> Action:
        return _ssh_action(host, layout, name, body, detail, **kw)

    copy_body = [
        f"cd {project}",
        f"iso {python} -m mita.remote.deploy _copy-hf-cache"
        f' --source "$REAL_HOME/.cache/huggingface/hub/{models.HF_OMNIVOICE_CACHE_NAME}"'
        f" --dest {q(dest_model.as_posix())} --repo-id {q(models.HF_OMNIVOICE_REPO_ID)} --root {root}",
    ]
    actions = [
        act(
            "copy-hf-omnivoice",
            copy_body,
            "copy k2-fsa/OmniVoice snapshot read-only into project HF cache, self-contained + verified",
            json_result=True,
        )
    ]

    def add_download(name: str, repo_id: str, required_files: tuple[str, ...], detail: str) -> None:
        body = [
            f"cd {project}",
            f"iso {python} -m mita.remote.deploy _download-hf-repo --repo-id {q(repo_id)} "
            + " ".join(f"--required-file {q(item)}" for item in required_files)
            + f" --root {root}",
        ]
        actions.append(act(name, body, detail, offline=False, json_result=True))

    if include_eval_asr_model:
        add_download(
            "download-eval-asr-model", models.EVAL_ASR_REPO_ID, models.EVAL_ASR_REQUIRED_FILES,
            f"explicit cache download {models.EVAL_ASR_REPO_ID} into project HF cache "
            "(needed by offline WER eval; volume reported)",
        )
    if qwen_required:
        add_download(
            "download-qwen", models.QWEN_REPO_ID, models.QWEN_REQUIRED_FILES,
            f"explicit cache download {models.QWEN_REPO_ID} into project HF cache "
            "(required by configs without init_from_checkpoint)",
        )
    return actions


def verification_actions(
    host: str,
    layout: paths.ServerLayout,
    *,
    include_eval_asr_model: bool = True,
) -> list[Action]:
    project = q(layout.project.as_posix())
    locks = (layout.runtime / "locks").as_posix()

    def act(name: str, body: Sequence[str], detail: str) -> Action:
        return _ssh_action(host, layout, name, body, detail)

    actions: list[Action] = []
    if include_eval_asr_model:
        wer_cuda_code = (
            "import ctranslate2; "
            "count = ctranslate2.get_cuda_device_count(); "
            "assert count >= 1, f'ctranslate2 sees no CUDA device: {count}'; "
            "from mita.eval import wer; "
            "model, device, compute = wer.load_asr(); "
            "assert device == 'cuda' and compute == 'float16', (device, compute); "
            "print('ctranslate2_cuda_devices', count, '| ASR large-v3', device, compute, 'ok')"
        )
        wer_detail = "real WER stack CUDA init in project venv (ctranslate2 + wer.load_asr WhisperModel cuda/float16)"
    else:
        wer_cuda_code = (
            "import ctranslate2; "
            "count = ctranslate2.get_cuda_device_count(); "
            "assert count >= 1, f'ctranslate2 sees no CUDA device: {count}'; "
            "print('ctranslate2_cuda_devices', count, "
            "'| ASR model verification skipped because include_eval_asr_model=False')"
        )
        wer_detail = "ctranslate2 CUDA device check only (ASR model download disabled)"
    # ctranslate2 dlopens libcublas.so.12/libcudnn.so.9 by soname; pip nvidia libs live in
    # site-packages/nvidia/*/lib and must be on LD_LIBRARY_PATH before the interpreter starts.
    wer_cuda_body = [
        f"cd {project}",
        'NV_LIBS=""',
        f"for d in {q(layout.project_venv.as_posix())}/lib/python*/site-packages/nvidia/*/lib; do",
        '  if [ -d "$d" ]; then NV_LIBS="${NV_LIBS:+$NV_LIBS:}$d"; fi',
        "done",
        '[ -n "$NV_LIBS" ] || { echo "no nvidia/*/lib directories found under '
        + layout.project_venv.as_posix()
        + '" >&2; exit 53; }',
        'echo "cuda_lib_dirs=$NV_LIBS"',
        f"iso LD_LIBRARY_PATH=\"$NV_LIBS${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\" "
        f"{q(layout.project_python.as_posix())} -c {q(wer_cuda_code)}",
    ]
    actions.append(act("verify-project-wer-cuda", wer_cuda_body, wer_detail))

    hf_hub_cache = str(layout.hf_hub_cache)
    offline_body = [
        f"cd {project}",
        _py_c(
            layout.project_python.as_posix(),
            "from huggingface_hub import snapshot_download; "
            f"p = snapshot_download('{models.HF_OMNIVOICE_REPO_ID}', local_files_only=True); "
            f"assert str(p).startswith({hf_hub_cache!r}), p; "
            "print('project snapshot', p)",
        ),
        _py_c(
            layout.vendor_python.as_posix(),
            "from huggingface_hub import snapshot_download; from transformers import AutoTokenizer; "
            f"p = snapshot_download('{models.HF_OMNIVOICE_REPO_ID}', local_files_only=True); "
            f"assert str(p).startswith({hf_hub_cache!r}), p; "
            "t = AutoTokenizer.from_pretrained(p, local_files_only=True); "
            "print('vendor tokenizer', len(t))",
        ),
    ]
    if include_eval_asr_model:
        offline_body.append(
            _py_c(
                layout.project_python.as_posix(),
                "from huggingface_hub import snapshot_download; "
                f"p = snapshot_download('{models.EVAL_ASR_REPO_ID}', local_files_only=True); "
                f"assert str(p).startswith({hf_hub_cache!r}), p; "
                "print('eval asr snapshot', p)",
            )
        )
    actions.append(act(
        "verify-offline-hf",
        offline_body,
        "verify offline HF snapshot + tokenizer loads from project cache only (HF_HUB_OFFLINE=1)",
    ))

    baseline = layout.runtime / "locks" / "external-state.before"
    verify_body = [
        *sync.external_state_stat_fn(),
        f"OLD=\"$(cat {q(baseline.as_posix())})\"",
        'NEW="$(stat_ext)"',
        'if [ "$NEW" != "$OLD" ]; then echo "external path state changed"; echo "$OLD"; echo "$NEW"; exit 40; fi',
        "for f in project-freeze.txt vendor-freeze.txt eval_v2-freeze.txt; do",
        f"  [ -s {q(locks)}/$f ] || {{ echo \"missing freeze $f\"; exit 41; }}",
        "done",
        'echo "external paths unchanged; freezes present"',
    ]
    actions.append(
        act("verify-isolation", verify_body, "compare external path metadata before/after; require saved freezes")
    )
    return actions
