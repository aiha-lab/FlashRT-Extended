"""Pi0.5 prompt tokenizer equivalent to openpi's ``PaligemmaTokenizer``.

Why this exists
---------------
openpi tokenizes the *normalized robot state as given* (9 dims for this
checkpoint): ``TokenizePrompt`` runs before ``PadStatesAndActions`` in both the
AIHA fork and upstream openpi. FlashRT's Thor frontend tries
``openpi.models.tokenizer.PaligemmaTokenizer`` first and, when openpi is not
importable (the ``flashrt:dev`` image), falls back to ``format_pi05_prompt``,
which zero-pads the state to 32 dims before discretizing. That turns a 39-57
token prompt into a 138-149 token prompt the model never saw in training.

``install_flashrt_hook()`` replaces FlashRT's tokenizer factory with
``OpenpiEquivalentTokenizer`` so that FlashRT's own ``set_prompt`` path (and
therefore its fixed state-prompt graph mode) sees exactly the openpi tokens.

This module only needs numpy + sentencepiece, so the openpi reference
environment can import it to check token equality (tools/check_tokenizer.py).
"""

from __future__ import annotations

import os
import pathlib

import numpy as np

# Exceptions that FlashRT's ``embed_prompt_torch`` catches and answers with the
# 32-dim padded fallback. The tokenizer must never let these escape, or the
# wrong prompt would be built silently.
_FALLBACK_TRIGGERS = (ImportError, FileNotFoundError, OSError, RuntimeError)


class TokenizerError(ValueError):
    """Raised instead of any exception type FlashRT would swallow."""


def clean_text(prompt: str) -> str:
    return prompt.strip().replace("_", " ").replace("\n", " ")


def discretize_state(state) -> np.ndarray:
    """openpi: ``np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1``.

    No padding, float64 bins, dtype of ``state`` preserved (same as openpi).
    """
    state = np.asarray(state)
    if state.ndim != 1:
        raise TokenizerError(f"state must be 1-D, got shape {state.shape}")
    return np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1


def format_prompt(prompt: str, state) -> str:
    """Pi0.5 discrete-state prompt, byte-identical to openpi's."""
    state_str = " ".join(map(str, discretize_state(state)))
    return f"Task: {clean_text(prompt)}, State: {state_str};\nAction: "


def _tokenizer_model_candidates() -> list[pathlib.Path]:
    out = []
    env = os.environ.get("FLASH_RT_PALIGEMMA_TOKENIZER")
    if env:
        out.append(pathlib.Path(env).expanduser())
    home = pathlib.Path.home()
    out += [
        home / ".cache" / "flash_rt" / "paligemma_tokenizer.model",
        home / ".cache" / "openpi" / "big_vision" / "paligemma_tokenizer.model",
        pathlib.Path("/opt/tokenizer/paligemma_tokenizer.model"),
    ]
    return out


def load_sentencepiece(model_path: str | os.PathLike | None = None):
    """Load the PaliGemma SentencePiece model (the file openpi downloads)."""
    import sentencepiece

    if model_path is None:
        tried = _tokenizer_model_candidates()
        model_path = next((p for p in tried if p.is_file()), None)
        if model_path is None:
            raise TokenizerError(
                "paligemma_tokenizer.model not found; tried:\n  "
                + "\n  ".join(map(str, tried))
                + "\nSet FLASH_RT_PALIGEMMA_TOKENIZER.")
    sp = sentencepiece.SentencePieceProcessor()
    if not sp.Load(str(model_path)):
        raise TokenizerError(f"failed to load SentencePiece model {model_path}")
    return sp


class OpenpiEquivalentTokenizer:
    """Same interface and output as ``openpi.models.tokenizer.PaligemmaTokenizer``.

    One intentional difference: a prompt longer than ``max_len`` raises
    ``TokenizerError`` instead of being truncated with a warning. Truncation
    would cut state tokens and silently change the policy input.
    """

    def __init__(self, max_len: int = 48, sp=None):
        self._max_len = int(max_len)
        self._sp = sp if sp is not None else load_sentencepiece()

    @property
    def max_len(self) -> int:
        return self._max_len

    def encode(self, prompt: str, state=None) -> list[int]:
        """Unpadded token ids, as openpi builds them before padding."""
        if state is not None:
            return list(self._sp.encode(format_prompt(prompt, state), add_bos=True))
        # Pi0 format (state not in the prompt); kept for interface parity.
        return list(self._sp.encode(clean_text(prompt), add_bos=True)) + list(self._sp.encode("\n"))

    def tokenize(self, prompt: str, state=None) -> tuple[np.ndarray, np.ndarray]:
        try:
            tokens = self.encode(prompt, state)
        except TokenizerError:
            raise
        except _FALLBACK_TRIGGERS as e:  # never let FlashRT fall back silently
            raise TokenizerError(f"tokenization failed: {type(e).__name__}: {e}") from e
        n = len(tokens)
        if n > self._max_len:
            raise TokenizerError(
                f"prompt is {n} tokens, more than max_len={self._max_len}. "
                "Raise --state-prompt-fixed-max-len (fixed mode) or shorten the prompt.")
        pad = self._max_len - n
        mask = [True] * n + [False] * pad
        tokens = tokens + [False] * pad  # openpi pads with False (== 0)
        return np.asarray(tokens), np.asarray(mask)

    def prompt_len(self, prompt: str, state=None) -> int:
        return len(self.encode(prompt, state))


_HOOK_STATE: dict = {}


def install_flashrt_hook(sp=None) -> None:
    """Route FlashRT's Pi0.5 prompt tokenization through this module.

    ``flash_rt.core.thor_frontend_utils.embed_prompt_torch`` looks up the module
    global ``_openpi_paligemma_tokenizer(max_len)`` at call time, so replacing
    it is enough. The SentencePiece model is loaded eagerly here so that a
    missing file fails at startup instead of triggering FlashRT's fallback.
    """
    import flash_rt.core.thor_frontend_utils as tfu

    if _HOOK_STATE.get("installed"):
        return
    sp = sp if sp is not None else load_sentencepiece()
    cache: dict[int, OpenpiEquivalentTokenizer] = {}

    def factory(max_len: int) -> OpenpiEquivalentTokenizer:
        key = int(max_len)
        if key not in cache:
            cache[key] = OpenpiEquivalentTokenizer(key, sp=sp)
        return cache[key]

    _HOOK_STATE.update(installed=True, original=tfu._openpi_paligemma_tokenizer, sp=sp)
    tfu._openpi_paligemma_tokenizer = factory


def hook_installed() -> bool:
    try:
        import flash_rt.core.thor_frontend_utils as tfu
    except ImportError:
        return False
    return bool(_HOOK_STATE.get("installed")) and getattr(
        tfu._openpi_paligemma_tokenizer, "__name__", "") == "factory"
