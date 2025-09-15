def aggregate_attributions(prompt: str, attributions: list[dict], segments: list[str]) -> list[dict]:
    """
    Aggregate attributions by segment.

    Args:
        prompt (str): Prompt.
        attributions (list[dict]): List of attributions.
        segments (list[str]): List of segments.

    Returns:
        list[dict]: List of aggregated attributions.
    """
    # segements should be equal to the prompt when concat them together
    if "".join(segments) != prompt:
        return attributions

    attr_idx = 0
    aggregated_attributions = []
    for segment in segments:
        original_segment = segment
        segment = segment.lstrip()
        segment_score = 0
        while len(segment) > 0:
            token = attributions[attr_idx]["token"].lstrip()
            if not segment.startswith(token):
                raise ValueError(
                    f"Segment and attribution token mismatch: {segment} not starts with {token}")
            segment_score += attributions[attr_idx]["score"]
            segment = segment[len(token):].lstrip()
            attr_idx += 1
        aggregated_attributions.append({"token": original_segment, "score": segment_score})

    return aggregated_attributions
