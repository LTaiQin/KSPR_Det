"""Configuration and domain slot presets matching KSPR-Det manuscript & supplementary material."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional


PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PACKAGE_DIR / "prompts"
SCHEMAS_DIR = PACKAGE_DIR / "schemas"

ALLOWED_ASPECT_TYPES = (
    "local_composition",
    "surface_state",
    "texture",
    "shape",
    "color_pattern",
    "visible_part_arrangement",
)

DOMAIN_SLOT_PRESETS: Dict[str, List[str]] = {
    "food": [
        "ingredients",
        "cooking_process",
        "sauce_or_seasoning",
        "texture",
    ],
    "bird": [
        "plumage_color_pattern",
        "body_shape_and_size",
        "beak_and_head_marks",
        "wings_tail_and_legs",
    ],
    "dog": [
        "coat_color_and_texture",
        "ear_and_muzzle_shape",
        "body_build_and_size",
        "tail_and_markings",
    ],
    "car": [
        "body_style_and_silhouette",
        "front_grille_and_headlights",
        "wheel_and_trim_details",
        "rear_and_roofline",
    ],
    "general": [
        "primary_parts",
        "overall_shape_and_structure",
        "surface_material_and_texture",
        "typical_color_and_markings",
    ],
}


@dataclass
class KSPRConfig:
    """Hyperparameters fixed in Table S1 of the KSPR-Det Supplementary Material."""

    # Endpoint & generator (defaults to Aliyun DashScope + Qwen2.5-VL-72B-Instruct; overridable via CLI or env vars)
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen2.5-vl-72b-instruct"
    vision_model: str = ""  # defaults to `model` when empty (qwen2.5-vl-72b-instruct supports both text & vision)
    model_revision: str = "provider-managed"
    json_mode: bool = True  # pass response_format={"type": "json_object"} when supported
    disable_thinking: bool = True  # pass extra_body={"enable_thinking": False} to avoid hidden CoT token burn
    allow_markdown_fence: bool = False  # strict Supplementary mode rejects text outside JSON by default
    max_tokens: int = 4096  # auto-escalates up to 8192 on finish_reason=='length'
    max_attempts: int = 3
    retry_delay: float = 5.0
    retry_backoff: float = 1.5
    request_timeout: float = 120.0
    max_workers: int = 10

    # Stage temperatures / top_p (Table S1)
    structured_record_temperature: float = 0.2
    structured_record_top_p: Optional[float] = 1.0
    base_evidence_temperature: float = 0.2
    base_evidence_top_p: Optional[float] = 1.0
    association_temperature: float = 0.2
    association_top_p: Optional[float] = 1.0
    cfcr_temperature: float = 0.2
    cfcr_top_p: Optional[float] = 1.0
    initial_candidate_temperature: float = 0.7
    initial_candidate_top_p: Optional[float] = None
    refinement_temperature: float = 0.8
    refinement_top_p: Optional[float] = None

    # Domain & schema
    domain: str = "food"
    ordered_slots: List[str] = field(default_factory=lambda: list(DOMAIN_SLOT_PRESETS["food"]))
    max_cues_per_slot: int = 6  # 0 = unlimited; capping at 5-6 prevents bloated Stage 3 Atlas token usage

    # Base crop evidence (Section 3.2.1)
    m_base: int = 10
    p_base: int = 5
    crop_sample_seed: int = 42
    min_crop_size: int = 8
    crop_max_side: int = 0  # 0 = keep original crop resolution (no downscaling)
    cfcr_max_side: int = 0  # 0 = keep original image resolution (no downscaling)
    jpeg_quality: int = 95

    # Fixed CLIP critic & Atlas retrieval (Eqs. 2-6)
    clip_model_name: str = "ViT-B/32"
    class_template: str = "a photo of a {}"
    k_comp: int = 5
    k_ret: int = 10
    max_atlas_evidence_in_prompt: int = 15  # cap top-weighted union entries passed into Stage 5 prompt
    lambda_base: float = 0.9
    lambda_novel: float = 0.9
    dedup_cosine_threshold: float = 0.98
    low_match_threshold: float = 0.0
    fallback_strategy: str = "relaxed_atlas"  # "relaxed_atlas" or "record_only"
    reconstruct_empty_base: bool = True  # reconstruct declared base classes with 0 training boxes via KSPR
    compact_prompt_output: bool = True  # request compact JSON & concise wording to minimize output token cost

    # Novel iterative reconstruction (Algorithm 1)
    refinement_rounds: int = 4
    candidates_per_call: int = 10
    p_target: int = 5

    # Controlled modes: "kspr", "no_atlas", "shuffled_atlas", "direct_retrieval"
    mode: str = "kspr"
    shuffle_seed: int = 0
    direct_retrieval_k: int = 10

    # CFCR appearance extraction (Section 3.3)
    cfcr_max_aspects: int = 32
    audit_version: str = "kspr-audit-v1"

    # Execution flags
    mock: bool = False
    device: Optional[str] = None

    def config_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def resolve_slots(self) -> List[str]:
        if self.ordered_slots:
            return list(self.ordered_slots)
        if self.domain in DOMAIN_SLOT_PRESETS:
            return list(DOMAIN_SLOT_PRESETS[self.domain])
        return list(DOMAIN_SLOT_PRESETS["general"])
