"""Checkpoint loading, single-observation inference and receding-horizon control."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .model import ACTION_DIM, HISTORY, PARAMETERS, WideLI

REPO_ID = "XUDONG725/LI-JEPA-542.60M"
REVISION = "8738b5c92818b77ef16d61fd9f7cbaa360dd22be"
SHA256 = "6e002ad614066ffcb39d85ca08cbafbf6d994eba732a81d75e54f730f9dff906"
SIGLIP_ID = "google/siglip-base-patch16-224"
SIGLIP_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
REPLAN = 5


def checkpoint_path(path: str | Path | None = None) -> Path:
    """Use the pinned public release, or its verified local copy."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, "policy.pt", revision=REVISION)
    path = Path(path)
    digest = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected the w16-5500 release.")
    return path


@torch.inference_mode()
def encode_text(instruction: str, siglip_dir: str | Path | None = None) -> np.ndarray:
    """Encode once per instruction on CPU. Pass an existing directory for offline use."""
    if not instruction.strip():
        raise ValueError("The instruction must be nonempty.")
    from transformers import AutoTokenizer, SiglipTextModel

    source = str(siglip_dir) if siglip_dir is not None else SIGLIP_ID
    opts = {"local_files_only": True} if siglip_dir is not None else {"revision": SIGLIP_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    encoder = SiglipTextModel.from_pretrained(source, use_safetensors=True, **opts).eval()
    inputs = tokenizer(
        [instruction], return_tensors="pt", truncation=True, padding="max_length", max_length=64
    )
    vector = torch.nn.functional.normalize(encoder(**inputs).pooler_output, dim=-1)
    return vector[0].cpu().numpy().copy()


def _vector(value, length: int, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float32)
    if a.shape != (length,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite ({length},) vector.")
    return a


def libero_observation(obs) -> tuple[np.ndarray, np.ndarray]:
    """Use the native LIBERO camera orientation and state order."""
    rgb = np.stack([obs["agentview_image"], obs["robot0_eye_in_hand_image"]])
    q = np.concatenate([obs["robot0_eef_pos"], obs["robot0_gripper_qpos"], obs["robot0_joint_pos"]])
    return rgb, q.astype(np.float32)


def _history(actions: np.ndarray | None) -> np.ndarray:
    result = np.zeros((HISTORY, ACTION_DIM), dtype=np.float32)
    if actions is not None:
        a = np.asarray(actions, dtype=np.float32)
        if a.ndim != 2 or a.shape[1] != ACTION_DIM or not np.isfinite(a).all():
            raise ValueError("history must have shape (N,7) with finite values.")
        if len(a):
            recent = a[-HISTORY:]
            result[-len(recent) :] = recent
    return result


@dataclass(frozen=True)
class Prediction:
    actions: np.ndarray  # (10,7) in environment units
    intent: np.ndarray  # (128,) predicted latent


class Policy:
    """Inference adapter for the published EMA weights. Inputs are unnormalized."""

    def __init__(self, checkpoint: str | Path | None = None, device: str = "cpu"):
        self.device = torch.device(device)
        ck = torch.load(
            checkpoint_path(checkpoint), weights_only=True, mmap=True, map_location="cpu"
        )
        with torch.device("meta"):
            model = WideLI(16)
        model.load_state_dict(ck["net"], strict=True, assign=True)
        if sum(p.numel() for p in model.parameters()) != PARAMETERS:
            raise RuntimeError("Unexpected model size.")
        self.model = model.eval().to(device=self.device, memory_format=torch.channels_last)
        self.mu = ck["mu"].to(self.device)
        self.std = ck["std"].to(self.device)
        self.scale = ck["scale"].to(self.device)

    @torch.inference_mode()
    def predict(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        language: np.ndarray,
        history: np.ndarray | None = None,
    ) -> Prediction:
        """Predict one 10-step chunk using the latest five executed actions."""
        images = np.asarray(rgb)
        if images.shape != (2, 128, 128, 3) or images.dtype != np.uint8:
            raise ValueError("rgb must be uint8 (2,128,128,3) in external, wrist order.")
        q = _vector(state, 12, "state")
        text = _vector(language, 768, "language")
        if not np.isclose(np.linalg.norm(text), 1.0, atol=1e-3):
            raise ValueError("language must be a unit-normalized SigLIP text embedding.")
        img = torch.tensor(images.copy(), device=self.device, dtype=torch.float32) / 255
        state_t = (torch.tensor(q.copy(), device=self.device) - self.mu) / self.std
        hist = torch.tensor(_history(history), device=self.device)
        hist[:, :6] /= self.scale
        lang = torch.tensor(text.copy(), device=self.device)
        raw, z = self.model(img[None], state_t[None], hist[None], lang[None])
        if not (torch.isfinite(raw).all() and torch.isfinite(z).all()):
            raise FloatingPointError("Non-finite action or intent output.")
        motion = (raw[0, :, :6] * self.scale).clamp(-1, 1)
        grip = torch.where(raw[0, :, 6:] > 0, 1.0, -1.0)
        return Prediction(torch.cat([motion, grip], -1).cpu().numpy(), z[0].cpu().numpy())


class Controller:
    """Single LIBERO episode. Call act once per environment step and reset between episodes."""

    def __init__(self, policy: Policy, language: np.ndarray):
        self.policy = policy
        self.language = _vector(language, 768, "language").copy()
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._chunk = None
        self._index = 0

    def act(self, observation) -> np.ndarray:
        """Assumes the caller executes each returned action unchanged."""
        if self._index == 0:
            rgb, state = libero_observation(observation)
            pred = self.policy.predict(rgb, state, self.language, self._previous)
            self._chunk = pred.actions[:REPLAN].copy()
        action = self._chunk[self._index].copy()
        self._index = (self._index + 1) % REPLAN
        if self._index == 0:
            self._previous = self._chunk
        return action
