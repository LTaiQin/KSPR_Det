"""Frozen CLIP ViT-B/32 encoder and fixed KSPR critic equations (Eqs. 2, 3, 5, 6)."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


class BaseClipEncoder:
    """Interface for frozen text/image embedding encoders returning L2-normalized float32 arrays."""

    dim: int = 512

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        raise NotImplementedError


class OpenAIClipEncoder(BaseClipEncoder):
    """Frozen OpenAI CLIP ViT-B/32 encoder (512-d) matching KSPR-Det."""

    def __init__(self, model_name: str = "ViT-B/32", device: Optional[str] = None, batch_size: int = 128):
        import torch
        import clip

        self.torch = torch
        self.clip = clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.text_projection.shape[1])
        self._text_cache: Dict[str, np.ndarray] = {}

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        missing: List[str] = []
        missing_set = set()
        for t in texts:
            if t not in self._text_cache and t not in missing_set:
                missing.append(t)
                missing_set.add(t)

        if missing:
            with self.torch.no_grad():
                for start in range(0, len(missing), self.batch_size):
                    batch = missing[start : start + self.batch_size]
                    tokens = self.clip.tokenize(batch, truncate=True).to(self.device)
                    feats = self.model.encode_text(tokens).float()
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    arr = feats.cpu().numpy().astype(np.float32)
                    for txt, vec in zip(batch, arr):
                        self._text_cache[txt] = vec

        return np.stack([self._text_cache[t] for t in texts], axis=0).astype(np.float32)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        outs: List[np.ndarray] = []
        with self.torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                tensors = self.torch.stack([self.preprocess(im.convert("RGB")) for im in batch]).to(self.device)
                feats = self.model.encode_image(tensors).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                outs.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0).astype(np.float32)


class DeterministicMockEncoder(BaseClipEncoder):
    """Deterministic bag-of-tokens 512-d encoder for fast offline unit tests without GPU/weights."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _embed_tokens(self, tokens: Sequence[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
            # Add bigram-like secondary projection for smoother cosine scores
            idx2 = int.from_bytes(h[8:12], "little") % self.dim
            sign2 = 1.0 if (h[12] & 1) == 0 else -1.0
            vec[idx2] += 0.5 * sign2
        if np.linalg.norm(vec) < 1e-12:
            vec[0] = 1.0
        return l2_normalize(vec).astype(np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = []
        for t in texts:
            toks = [w for w in "".join(ch.lower() if ch.isalnum() else " " for ch in t).split() if w]
            vecs.append(self._embed_tokens(toks or ["empty"]))
        return np.stack(vecs, axis=0).astype(np.float32)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = []
        for im in images:
            arr = np.asarray(im.convert("RGB").resize((16, 16)), dtype=np.float32).reshape(-1)
            vec = np.zeros(self.dim, dtype=np.float32)
            n = min(len(arr), self.dim)
            vec[:n] = arr[:n]
            vecs.append(l2_normalize(vec).astype(np.float32))
        return np.stack(vecs, axis=0).astype(np.float32)


def build_encoder(clip_model_name: str = "ViT-B/32", device: Optional[str] = None, mock: bool = False) -> BaseClipEncoder:
    if mock:
        return DeterministicMockEncoder(dim=512)
    return OpenAIClipEncoder(model_name=clip_model_name, device=device)


class FixedCLIPCritic:
    """Fixed CLIP-based critic implementing Eqs. 2, 3, 5, and 6 of KSPR-Det."""

    def __init__(
        self,
        encoder: BaseClipEncoder,
        all_categories: Sequence[str],
        class_template: str = "a photo of a {}",
        k_comp: int = 5,
        lambda_base: float = 0.9,
        lambda_novel: float = 0.9,
    ):
        self.encoder = encoder
        self.all_categories = list(all_categories)
        self.class_template = class_template
        self.k_comp = k_comp
        self.lambda_base = lambda_base
        self.lambda_novel = lambda_novel

        self.cat_to_idx = {c: i for i, c in enumerate(self.all_categories)}
        templated = [self.class_template.format(c) for c in self.all_categories]
        self.template_embs = self.encoder.encode_texts(templated)  # (C, D), L2-normalized

        # Precompute fixed K_comp nearest competitor indices for every category (Section 3.2.1)
        sim_matrix = self.template_embs @ self.template_embs.T
        self.competitors: Dict[str, List[int]] = {}
        k_eff = min(self.k_comp, max(0, len(self.all_categories) - 1))
        for i, cat in enumerate(self.all_categories):
            sims = sim_matrix[i].copy()
            sims[i] = -np.inf
            if k_eff > 0:
                top_idx = np.argsort(-sims)[:k_eff].tolist()
            else:
                top_idx = []
            self.competitors[cat] = top_idx

    def semantic_discriminability(self, text_embs: np.ndarray, category: str) -> np.ndarray:
        """S_SD(D, c) = cos(phi_T(D), t(c)) - max_{c' in C_comp(c)} cos(phi_T(D), t(c'))."""
        idx = self.cat_to_idx[category]
        target_sim = text_embs @ self.template_embs[idx]
        comp_indices = self.competitors[category]
        if not comp_indices:
            return target_sim.astype(np.float32)
        comp_sims = text_embs @ self.template_embs[comp_indices].T
        max_comp = np.max(comp_sims, axis=1)
        return (target_sim - max_comp).astype(np.float32)

    def score_base_descriptions(
        self,
        descriptions: Sequence[str],
        crop_images: Sequence[Image.Image],
        category: str,
    ) -> List[Dict[str, float]]:
        """Eq. (2): Q_base(D, I, c) = lambda_base * S_VF(D, I) + (1 - lambda_base) * S_SD(D, c)."""
        if not descriptions:
            return []
        text_embs = self.encoder.encode_texts(descriptions)
        img_embs = self.encoder.encode_images(crop_images)
        s_vf = np.sum(text_embs * img_embs, axis=1)
        s_sd = self.semantic_discriminability(text_embs, category)
        total = self.lambda_base * s_vf + (1.0 - self.lambda_base) * s_sd
        return [
            {
                "visual_fidelity": float(vf),
                "semantic_discriminability": float(sd),
                "total": float(tot),
            }
            for vf, sd, tot in zip(s_vf, s_sd, total)
        ]

    def score_association(
        self,
        retrieval_key: str,
        source_cue: str,
        visible_cue: str,
        elite_descriptions: Sequence[str],
    ) -> Tuple[float, float, float]:
        """Eq. (3): s_assoc(r, a | j, r_hat) = cos(phi_T(r), phi_T(r_hat)) * max_D cos(phi_T(a), phi_T(D))."""
        rk_emb, src_emb, vis_emb = self.encoder.encode_texts([retrieval_key, source_cue, visible_cue])
        elite_embs = self.encoder.encode_texts(elite_descriptions)
        sem_corr = float(np.dot(rk_emb, src_emb))
        vis_sup = float(np.max(elite_embs @ vis_emb)) if len(elite_embs) > 0 else 0.0
        return sem_corr * vis_sup, sem_corr, vis_sup

    def score_target_candidates(
        self,
        candidates: Sequence[str],
        serialized_record: str,
        category: str,
    ) -> List[Dict[str, float]]:
        """Eq. (5): Q_target(D, c_u) = lambda_novel * S_RF(D, R_u) + (1 - lambda_novel) * S_SD(D, c_u)."""
        if not candidates:
            return []
        cand_embs = self.encoder.encode_texts(candidates)
        rec_emb = self.encoder.encode_texts([serialized_record])[0]
        s_rf = cand_embs @ rec_emb
        s_sd = self.semantic_discriminability(cand_embs, category)
        total = self.lambda_novel * s_rf + (1.0 - self.lambda_novel) * s_sd
        return [
            {
                "record_fidelity": float(rf),
                "semantic_discriminability": float(sd),
                "total": float(tot),
            }
            for rf, sd, tot in zip(s_rf, s_sd, total)
        ]

    def encode_prototype(self, descriptions: Sequence[str], fallback_category: str) -> np.ndarray:
        """Eq. (6): z_T(c) = nu( (1/|D|) * sum_{D} nu(phi_T(D)) )."""
        if not descriptions:
            idx = self.cat_to_idx[fallback_category]
            return self.template_embs[idx].astype(np.float32)
        embs = self.encoder.encode_texts(descriptions)  # already L2-normalized
        mean_emb = np.mean(embs, axis=0)
        return l2_normalize(mean_emb).astype(np.float32)
