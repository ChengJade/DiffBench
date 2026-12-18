"""Frozen DiffBench primary-dimension and subdimension taxonomy."""

from __future__ import annotations

TAXONOMY: dict[str, dict[str, str]] = {
    "layout": {
        "page_geometry": "Page size, aspect ratio, margins, or page-level geometry.",
        "layout_skeleton": "Major regions, columns, sections, or structural layout skeleton.",
        "global_composition": "Overall composition, balance, or page-level arrangement.",
    },
    "relation": {
        "position": "Relative or absolute placement of elements.",
        "alignment": "Alignment among elements or against shared guides.",
        "spacing": "Gaps, padding, margins, or density between elements.",
        "topology": "Overlap, containment, adjacency, layering, or connection relationships.",
        "flow": "Wrapping, reading order, local flow, or sequence relationships.",
    },
    "content_integrity": {
        "text_and_data": "Textual, numeric, or data content presence and correctness.",
        "visual_content": "Photographs, illustrations, plots, or other visual content.",
        "symbols_and_graphics": "Icons, logos, symbols, and graphical marks.",
        "structured_content": "Tables, charts, diagrams, lists, and other structured content.",
    },
    "visual_properties": {
        "color_and_appearance": "Color, fill, opacity, texture, or general appearance.",
        "typography": "Font family, weight, style, line height, or text rendering.",
        "size_and_shape": "Intrinsic element size, dimensions, proportions, or shape.",
        "border_and_effects": "Borders, corners, shadows, outlines, and visual effects.",
    },
}

PRIMARY_DIMENSIONS: tuple[str, ...] = tuple(TAXONOMY)
SUBDIMENSIONS: tuple[str, ...] = tuple(
    child for children in TAXONOMY.values() for child in children
)
TAXONOMY_VERSION = "1"


def canonical_dimensions(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    unique = set(values)
    unknown = unique - set(PRIMARY_DIMENSIONS)
    if unknown:
        raise ValueError(f"Unknown primary dimensions: {sorted(unknown)}")
    if len(unique) != len(values):
        raise ValueError("Primary dimensions must not contain duplicates")
    return tuple(value for value in PRIMARY_DIMENSIONS if value in unique)


def canonical_subdimensions(
    dimension: str, values: list[str] | tuple[str, ...]
) -> tuple[str, ...]:
    if dimension not in TAXONOMY:
        raise ValueError(f"Unknown primary dimension: {dimension}")
    unique = set(values)
    unknown = unique - set(TAXONOMY[dimension])
    if unknown:
        raise ValueError(
            f"Invalid subdimensions for {dimension}: {sorted(unknown)}"
        )
    if len(unique) != len(values):
        raise ValueError(f"Subdimensions for {dimension} must not contain duplicates")
    if not unique:
        raise ValueError(f"At least one subdimension is required for {dimension}")
    return tuple(value for value in TAXONOMY[dimension] if value in unique)
