"""OpenAI-compatible LVLM client with env-var key rotation, strict JSON retry, disk caching, telemetry, and mock mode."""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .config import ALLOWED_ASPECT_TYPES, KSPRConfig
from .text_utils import parse_strict_json_object, sha256_text


def load_api_keys_from_env() -> List[str]:
    """Load API keys strictly from environment variables (never hardcode secrets)."""
    keys: List[str] = []
    pool_raw = os.environ.get("KSPR_API_KEYS", "")
    if pool_raw.strip():
        keys.extend([k.strip() for k in pool_raw.split(",") if k.strip()])
    for var in ("KSPR_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def pil_image_to_data_url(image: Image.Image, max_side: int = 0, quality: int = 95) -> str:
    rgb = image.convert("RGB")
    if max_side > 0 and max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


class LVLMClient:
    """Thread-safe LVLM API client implementing Supplementary runtime validation, caching, and usage telemetry."""

    def __init__(self, cfg: KSPRConfig, cache_dir: Path, api_keys: Optional[Sequence[str]] = None):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._key_idx = 0
        self._stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {
                "requests": 0,
                "cache_hits": 0,
                "remote_calls": 0,
                "retries": 0,
                "validation_failures": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "elapsed_seconds": 0.0,
            }
        )

        if cfg.mock:
            self.api_keys = ["mock-key"]
            if not self.cfg.model:
                self.cfg.model = "mock-lvlm"
            if not self.cfg.vision_model:
                self.cfg.vision_model = self.cfg.model
        else:
            if not self.cfg.base_url:
                self.cfg.base_url = os.environ.get("KSPR_BASE_URL", "") or os.environ.get("OPENAI_BASE_URL", "")
            if not self.cfg.model:
                self.cfg.model = os.environ.get("KSPR_MODEL", "") or os.environ.get("OPENAI_MODEL", "")
            if not self.cfg.vision_model:
                self.cfg.vision_model = os.environ.get("KSPR_VISION_MODEL", "") or self.cfg.model
            if not self.cfg.model:
                raise RuntimeError("No model specified. Pass --model or set KSPR_MODEL / OPENAI_MODEL.")
            self.api_keys = list(api_keys) if api_keys else load_api_keys_from_env()
            if not self.api_keys:
                raise RuntimeError(
                    "No API keys found. Set KSPR_API_KEYS (comma-separated), KSPR_API_KEY, DASHSCOPE_API_KEY, "
                    "or OPENAI_API_KEY, or pass --mock for an offline dry-run."
                )

    def _next_api_key(self) -> str:
        with self._lock:
            key = self.api_keys[self._key_idx % len(self.api_keys)]
            self._key_idx += 1
            return key

    def _cache_path(self, cache_key: str) -> Path:
        digest = sha256_text(cache_key)
        sub = self.cache_dir / digest[:2]
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{digest}.json"

    def _record_stat(self, stage: str, **increments: float) -> None:
        with self._lock:
            bucket = self._stats[stage]
            for k, v in increments.items():
                bucket[k] = bucket.get(k, 0.0) + v

    def get_usage_summary(self) -> Dict[str, Any]:
        with self._lock:
            per_stage = {k: dict(v) for k, v in sorted(self._stats.items())}
        totals: Dict[str, float] = defaultdict(float)
        for st in per_stage.values():
            for k, v in st.items():
                totals[k] += v
        return {
            "model": self.cfg.model,
            "vision_model": self.cfg.vision_model or self.cfg.model,
            "base_url": self.cfg.base_url,
            "totals": dict(totals),
            "per_stage": per_stage,
        }

    def save_usage_summary(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.get_usage_summary(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _call_remote(
        self,
        model_name: str,
        system_msg: str,
        user_msg: str,
        temperature: float,
        top_p: Optional[float],
        max_tokens: int,
        image: Optional[Image.Image] = None,
        image_max_side: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int], str]:
        from openai import OpenAI

        api_key = self._next_api_key()
        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.cfg.request_timeout,
        }
        if self.cfg.base_url:
            client_kwargs["base_url"] = self.cfg.base_url
        client = OpenAI(**client_kwargs)
        try:
            if image is not None:
                side = self.cfg.crop_max_side if image_max_side is None else image_max_side
                user_content: Any = [
                    {"type": "text", "text": user_msg},
                    {
                        "type": "image_url",
                        "image_url": {"url": pil_image_to_data_url(image, max_side=side, quality=self.cfg.jpeg_quality)},
                    },
                ]
            else:
                user_content = user_msg

            kwargs: Dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_content},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if top_p is not None:
                kwargs["top_p"] = top_p
            if self.cfg.json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if self.cfg.disable_thinking:
                kwargs["extra_body"] = {"enable_thinking": False}

            try:
                response = client.chat.completions.create(**kwargs)
            except Exception as first_exc:
                # Gracefully drop provider-specific kwargs (response_format / enable_thinking) if unsupported.
                err_low = str(first_exc).lower()
                retried_kwargs = False
                if "response_format" in err_low and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                    retried_kwargs = True
                if "enable_thinking" in err_low and "extra_body" in kwargs:
                    kwargs.pop("extra_body", None)
                    retried_kwargs = True
                if retried_kwargs:
                    response = client.chat.completions.create(**kwargs)
                else:
                    raise

            choice = response.choices[0]
            content = choice.message.content
            finish_reason = str(getattr(choice, "finish_reason", "") or "")
            if content is None:
                raise ValueError("Empty content returned by model endpoint.")
            usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            if getattr(response, "usage", None) is not None:
                usage_dict["prompt_tokens"] = int(getattr(response.usage, "prompt_tokens", 0) or 0)
                usage_dict["completion_tokens"] = int(getattr(response.usage, "completion_tokens", 0) or 0)
                usage_dict["total_tokens"] = int(getattr(response.usage, "total_tokens", 0) or 0)
            return content, usage_dict, finish_reason
        finally:
            client.close()

    def _call_mock(self, stage: str, mock_context: Dict[str, Any]) -> str:
        """Deterministic schema-compliant mock generator for end-to-end offline testing."""
        if stage == "structured_record":
            slots = mock_context["ordered_slots"]
            cat = mock_context["category_name"]
            domain = mock_context["domain"]
            tokens = [t for t in cat.lower().replace("-", " ").split() if len(t) > 2]
            seed_word = tokens[0] if tokens else "object"
            out_slots = {}
            for i, s in enumerate(slots):
                out_slots[s] = [
                    f"{s.replace('_', ' ')} feature {i + 1} with golden brown tone",
                    f"distinct {s.replace('_', ' ')} detail with layered surface ({seed_word[:3]}-grade)",
                ]
            return json.dumps({"domain": domain, "slots": out_slots, "uncertain_cues": []})

        if stage == "base_evidence":
            crop_idx = mock_context.get("crop_index", 0)
            variants = [
                "A compact rounded piece with golden seared ridges, glossy brown glaze, and fine chopped green bits on top.",
                "Sliced cylindrical segments with crisp pale edges, speckled brown surface, and glistening moisture.",
                "Layered folded strips showing matte pale exterior, darker toasted seams, and coarse grainy texture.",
                "Clustered diced cubes coated in amber translucent sauce with scattered pale seeds across the surface.",
                "Flat golden-brown patty with porous crust, seared edges, and uniform mottled surface coloration.",
            ]
            desc = variants[crop_idx % len(variants)]
            return json.dumps(
                {
                    "description": desc,
                    "aspects": [
                        {"type": "color_pattern", "text": "golden brown seared surface", "certainty": "high"},
                        {"type": "surface_state", "text": "glossy translucent glaze", "certainty": "high"},
                        {"type": "texture", "text": "coarse crisp layered exterior", "certainty": "medium"},
                    ],
                    "excluded_nonvisual_cues": [],
                }
            )

        if stage == "association_mining":
            record = mock_context["structured_record"]
            num_elites = max(1, mock_context.get("num_elite_descriptions", 1))
            assocs = []
            for slot in record["slot_order"]:
                for idx, cue_obj in enumerate(record["slots"].get(slot, [])):
                    cue_text = cue_obj["text"] if isinstance(cue_obj, dict) else cue_obj
                    assocs.append(
                        {
                            "structured_slot": slot,
                            "retrieval_key": cue_text,
                            "visible_cue": f"visible golden-brown layered texture aligned with {slot.replace('_', ' ')} cue {idx + 1}",
                            "support_description_numbers": [1 + (idx % num_elites)],
                            "status": "visual",
                            "reason": "Directly supported by the numbered crop-grounded elite description.",
                        }
                    )
            return json.dumps({"associations": assocs})

        if stage in ("initial_candidates", "atlas_refinement", "no_atlas_refinement", "direct_retrieval_refinement"):
            n = mock_context.get("num_candidates", 10)
            round_idx = mock_context.get("round_idx", 0)
            record = mock_context["structured_record"]
            slot_list = record["slot_order"]
            first_slot = slot_list[0]
            first_cue = (
                record["slots"][first_slot][0]["text"]
                if record["slots"].get(first_slot)
                else "layered structural feature"
            )
            num_ev = mock_context.get("num_evidence", 0)
            adjs = [
                "rounded golden-brown",
                "elongated layered",
                "compact crisp-edged",
                "glossy amber-coated",
                "matte pale-folded",
                "diced speckled",
                "sliced seared",
                "ridged toasted",
                "clustered glazed",
                "porous browned",
            ]
            cands = []
            for i in range(n):
                adj = adjs[(i + round_idx) % len(adjs)]
                text = (
                    f"An object showing {adj} surface geometry, visible seam edges, "
                    f"and fine grainy texture variant {round_idx}-{i + 1}."
                )
                item: Dict[str, Any] = {
                    "text": text,
                    "supporting_structured_cues": [{"slot": first_slot, "cue": first_cue}],
                    "excluded_nonvisual_cues": [],
                }
                if stage == "atlas_refinement":
                    item["supporting_atlas_evidence_numbers"] = [1] if num_ev > 0 else []
                elif stage == "direct_retrieval_refinement":
                    item["supporting_base_description_numbers"] = [1] if num_ev > 0 else []
                cands.append(item)
            return json.dumps({"candidates": cands})

        if stage == "cfcr":
            return json.dumps(
                {
                    "aspects": [
                        {"type": ALLOWED_ASPECT_TYPES[0], "text": "clustered sliced segments with green flecks"},
                        {"type": ALLOWED_ASPECT_TYPES[1], "text": "glossy dark amber glaze on surface"},
                        {"type": ALLOWED_ASPECT_TYPES[2], "text": "crisp browned outer ridges"},
                        {"type": ALLOWED_ASPECT_TYPES[3], "text": "compact rounded oval outline"},
                    ],
                    "excluded_or_uncertain": [],
                }
            )

        raise ValueError(f"Unknown mock stage: {stage}")

    def request_json(
        self,
        *,
        stage: str,
        cache_key: str,
        system_msg: str,
        user_msg: str,
        temperature: float,
        top_p: Optional[float],
        validator: Callable[[Dict[str, Any]], Dict[str, Any]],
        image: Optional[Image.Image] = None,
        image_max_side: Optional[int] = None,
        mock_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Request strict JSON response with caching, exponential backoff, telemetry, and exact-message retry."""
        self._record_stat(stage, requests=1)
        model_name = (self.cfg.vision_model or self.cfg.model) if image is not None else self.cfg.model
        cpath = self._cache_path(f"{stage}::{model_name}::think={not self.cfg.disable_thinking}::{cache_key}")
        if cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            self._record_stat(stage, cache_hits=1)
            return validator(cached["parsed"])

        last_err: Optional[Exception] = None
        cur_max_tokens = self.cfg.max_tokens
        for attempt in range(1, self.cfg.max_attempts + 1):
            t0 = time.monotonic()
            try:
                if self.cfg.mock:
                    raw = self._call_mock(stage, mock_context or {})
                    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    finish_reason = "stop"
                else:
                    raw, usage, finish_reason = self._call_remote(
                        model_name=model_name,
                        system_msg=system_msg,
                        user_msg=user_msg,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=cur_max_tokens,
                        image=image,
                        image_max_side=image_max_side,
                    )
                self._record_stat(
                    stage,
                    remote_calls=1,
                    elapsed_seconds=time.monotonic() - t0,
                    **usage,
                )
                if finish_reason == "length":
                    cur_max_tokens = min(8192, cur_max_tokens * 2)
                    raise ValueError(f"Output truncated (finish_reason=length); escalating max_tokens to {cur_max_tokens}.")
                obj = parse_strict_json_object(raw, allow_markdown_fence=self.cfg.allow_markdown_fence)
                validated = validator(obj)
                cpath.write_text(
                    json.dumps(
                        {
                            "stage": stage,
                            "model": model_name,
                            "usage": usage,
                            "raw_text": raw,
                            "parsed": validated,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                return validated
            except Exception as exc:
                last_err = exc
                if isinstance(exc, (ValueError, json.JSONDecodeError)):
                    self._record_stat(stage, validation_failures=1)
                if attempt < self.cfg.max_attempts:
                    self._record_stat(stage, retries=1)
                    if not self.cfg.mock:
                        delay = self.cfg.retry_delay * (self.cfg.retry_backoff ** (attempt - 1))
                        time.sleep(delay)

        raise RuntimeError(
            f"Stage '{stage}' failed after {self.cfg.max_attempts} attempts for key '{cache_key}': {last_err}"
        )
