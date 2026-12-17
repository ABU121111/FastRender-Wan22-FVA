"""Supported proxy formats and the text that describes what each preserves."""

PROXY_TYPES = {
    "graybox": (
        "graybox",
        "Preserve the proxy's scene layout, large shapes, character motion, and camera path frame by frame, "
        "and use the RGB first frame and text to guide materials, colors, and lighting.",
    ),
    "semantic": (
        "semantic",
        "Preserve each semantic region's class, outline, and position frame by frame, "
        "and use the RGB first frame and text to guide realistic colors, materials, and lighting.",
    ),
    "depth": (
        "depth",
        "Follow the depth video's visible geometry, depth ordering, and motion frame by frame, "
        "and use the RGB first frame and text to guide appearance.",
    ),
    "coarse_mesh": (
        "coarse mesh",
        "Preserve the represented meshes' placement, coarse silhouettes, motion, and camera path frame by frame, "
        "and use the RGB first frame and text to fill in fine geometry and appearance.",
    ),
}


def validate_proxy_type(proxy_type):
    if not isinstance(proxy_type, str) or proxy_type not in PROXY_TYPES:
        raise ValueError(f"Unknown proxy type {proxy_type!r}; expected one of {', '.join(PROXY_TYPES)}")
    return proxy_type
