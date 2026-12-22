from mobilerun.models.screen import ProjectedElement


def is_text_field(node: ProjectedElement) -> bool:
    """Classify editable screen elements consistently across agent consumers."""
    short = node.class_name.rsplit(".", 1)[-1].removeprefix("XCUIElementType").lower()
    return bool(
        node.editable is True
        or "edittext" in short
        or short
        in {"textfield", "securetextfield", "searchfield", "searchview", "autocompletetextview"}
        or (short == "textview" and (node.legacy_ios or node.class_name.startswith("XCUI")))
    )


def element_label(node: ProjectedElement, limit: int | None = 60, *, focused: bool = False) -> str:
    """Describe a target without repeating the contents of editable fields."""
    short = node.class_name.rsplit(".", 1)[-1].removeprefix("XCUIElementType") or "Element"
    password = node.password or "securetextfield" in short.lower()
    editable = password or focused or is_text_field(node)
    description = (
        node.description
        if not password and (not editable or node.description not in {node.label, node.value})
        else ""
    )
    label = next(
        (
            " ".join(value.split())
            for value in (
                node.hint if editable else node.label,
                description,
                node.resource_id,
            )
            if value.strip() and value not in {node.class_name, short}
        ),
        "",
    )
    if limit is not None and len(label) > limit:
        label = label[: limit - 1] + "…"
    return f'{short} "{label}"' if label else short
