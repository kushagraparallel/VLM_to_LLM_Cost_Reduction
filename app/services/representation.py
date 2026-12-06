"""Build a stable, provider-neutral representation of visual evidence."""

import json
import logging
import math
from typing import Any

from app.schemas import ImageStructure

logger = logging.getLogger(__name__)

# No tokenizer dependency is bundled, so prompt-size budgeting uses the common
# ~4-characters-per-token rule of thumb. It tends to over-count dense JSON
# (braces, quotes, decimals), which is the safe direction for a soft budget
# meant to stay clear of a hard provider context limit (e.g. Groq's 8K models).
_CHARS_PER_TOKEN_ESTIMATE = 4
DEFAULT_STRUCTURED_EVIDENCE_MAX_TOKENS = 6000

STRUCTURED_IMAGE_SYSTEM_INSTRUCTION = (
    "You are answering a question about an image using a structured visual-evidence "
    "representation created by OCR and object detection. Treat the supplied JSON as "
    "the only visual evidence available to you; it is an internal representation of "
    "the image, not the original image itself. OCR text may be incomplete or incorrect, "
    "and object detections may be missing or mistaken. Spatial relationships are "
    "geometric estimates derived from bounding boxes, not proof of interaction or intent. "
    "Do not invent details that are not supported by the representation. Clearly state "
    "uncertainty when the evidence is insufficient. Follow the user's request exactly."
)


def serialize_image_structure(structure: ImageStructure) -> str:
    """Serialize a structure consistently for a text-only model."""
    return json.dumps(
        structure.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _estimate_tokens(text: str) -> int:
    """Approximate a token count from character length (see module note)."""
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN_ESTIMATE))


def _compact_ocr_region(region: dict[str, Any]) -> dict[str, Any]:
    """Keep only what the text LLM needs; polygons/pixel boxes serve the
    frontend's evidence inspector, which already does not display them."""
    compact: dict[str, Any] = {"text": region.get("text", "")}
    if region.get("confidence") is not None:
        compact["confidence"] = region["confidence"]
    return compact


def _compact_detection(detection: dict[str, Any]) -> dict[str, Any]:
    """Drop the opaque class_id and the pixel bbox, which duplicates the
    normalized bbox already kept for spatial reasoning."""
    return {
        "label": detection.get("label", "unknown"),
        "confidence": detection.get("confidence"),
        "bbox_normalized": detection.get("bbox_normalized"),
    }


def build_prompt_evidence(
    structure: ImageStructure,
    *,
    max_tokens: int = DEFAULT_STRUCTURED_EVIDENCE_MAX_TOKENS,
) -> dict[str, Any]:
    """Build the JSON evidence actually sent to the text LLM.

    This always drops fields the LLM does not need (processing timings, OCR
    polygons/pixel boxes, detection class ids/pixel boxes): the full,
    uncompacted `ImageStructure` is still returned to the API/frontend and
    persisted separately, so nothing is lost for inspection or evaluation.

    If the compacted evidence still exceeds an approximate `max_tokens`
    budget, OCR regions and detections are dropped lowest-confidence first
    until it fits, so the prompt stays well clear of a hard provider context
    limit (e.g. Groq's 8K-token models) regardless of image complexity.
    """
    droppable: list[dict[str, Any]] = [
        {
            "kind": "ocr",
            "confidence": region.confidence if region.confidence is not None else -1.0,
            "payload": _compact_ocr_region(region.model_dump()),
        }
        for region in structure.ocr_regions
    ] + [
        {
            "kind": "detection",
            "confidence": detection.confidence,
            "payload": _compact_detection(detection.model_dump()),
        }
        for detection in structure.detections
    ]
    # Highest-confidence evidence survives trimming first.
    droppable.sort(key=lambda item: item["confidence"], reverse=True)

    def render(
        kept: list[dict[str, Any]],
        relationships: list[dict[str, Any]],
        omitted_ocr_regions: int,
        omitted_detections: int,
    ) -> dict[str, Any]:
        evidence: dict[str, Any] = {
            "schema_version": structure.schema_version,
            "image": structure.image,
            "ocr_regions": [item["payload"] for item in kept if item["kind"] == "ocr"],
            "detections": [item["payload"] for item in kept if item["kind"] == "detection"],
            "relationships": relationships,
        }
        # Included as soon as anything is dropped, so the metadata itself is
        # accounted for by the size check below rather than added afterward.
        if omitted_ocr_regions or omitted_detections:
            evidence["evidence_truncated"] = True
            evidence["omitted_ocr_regions"] = omitted_ocr_regions
            evidence["omitted_detections"] = omitted_detections
        return evidence

    def size_of(evidence: dict[str, Any]) -> int:
        return _estimate_tokens(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")))

    relationships = list(structure.relationships)
    omitted_ocr_regions = 0
    omitted_detections = 0
    evidence = render(droppable, relationships, omitted_ocr_regions, omitted_detections)
    estimated_tokens = size_of(evidence)

    while estimated_tokens > max_tokens and droppable:
        dropped = droppable.pop()  # lowest confidence, since sorted descending
        if dropped["kind"] == "ocr":
            omitted_ocr_regions += 1
        else:
            omitted_detections += 1
        evidence = render(droppable, relationships, omitted_ocr_regions, omitted_detections)
        estimated_tokens = size_of(evidence)

    # Relationships are derived, not primary evidence, and are already capped
    # upstream; trim them last, only if everything else was not enough.
    while estimated_tokens > max_tokens and relationships:
        relationships = relationships[: len(relationships) // 2]
        evidence = render(droppable, relationships, omitted_ocr_regions, omitted_detections)
        estimated_tokens = size_of(evidence)

    if omitted_ocr_regions or omitted_detections:
        logger.warning(
            "structured_evidence_truncated max_tokens=%s estimated_tokens=%s omitted_ocr_regions=%s omitted_detections=%s",
            max_tokens, estimated_tokens, omitted_ocr_regions, omitted_detections,
        )

    return evidence


def build_structured_user_message(
    user_prompt: str,
    structure: ImageStructure,
    *,
    max_tokens: int = DEFAULT_STRUCTURED_EVIDENCE_MAX_TOKENS,
) -> str:
    """Preserve the user prompt verbatim while appending structured evidence,
    compacted and bounded to an approximate token budget (see
    `build_prompt_evidence`)."""
    evidence = build_prompt_evidence(structure, max_tokens=max_tokens)
    serialized = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    return (
        f"User request (verbatim):\n{user_prompt}\n\n"
        f"Structured image evidence (JSON):\n{serialized}"
    )


def _intersection_over_union(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def build_spatial_relationships(
    detections: list[dict[str, Any]],
    *,
    max_relationships: int = 150,
) -> list[dict[str, Any]]:
    """Derive bounded geometric relationships from detection bounding boxes."""
    relationships: list[dict[str, Any]] = []
    for first_index, first in enumerate(detections):
        first_box = first.get("bbox_xyxy")
        if not first_box or len(first_box) != 4:
            continue
        first_center_x = (float(first_box[0]) + float(first_box[2])) / 2
        first_center_y = (float(first_box[1]) + float(first_box[3])) / 2

        for second_index in range(first_index + 1, len(detections)):
            second = detections[second_index]
            second_box = second.get("bbox_xyxy")
            if not second_box or len(second_box) != 4:
                continue
            overlap = _intersection_over_union(first_box, second_box)
            second_center_x = (float(second_box[0]) + float(second_box[2])) / 2
            second_center_y = (float(second_box[1]) + float(second_box[3])) / 2

            if overlap >= 0.15:
                relation = "overlaps"
            elif abs(second_center_x - first_center_x) >= abs(second_center_y - first_center_y):
                relation = "left_of" if first_center_x < second_center_x else "right_of"
            else:
                relation = "above" if first_center_y < second_center_y else "below"

            relationships.append(
                {
                    "subject_index": first_index,
                    "subject_label": first.get("label", "unknown"),
                    "relation": relation,
                    "object_index": second_index,
                    "object_label": second.get("label", "unknown"),
                    "overlap_iou": round(overlap, 4),
                }
            )
            if len(relationships) >= max_relationships:
                return relationships
    return relationships


def structure_to_dict(
    image_size: tuple[int, int],
    ocr_regions: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    processing: dict[str, float],
) -> ImageStructure:
    """Create a validated schema object from normalized service outputs."""
    width, height = image_size
    return ImageStructure(
        image={"width": width, "height": height, "color_mode": "RGB"},
        ocr_regions=ocr_regions,
        detections=detections,
        relationships=build_spatial_relationships(detections),
        processing=processing,
    )
