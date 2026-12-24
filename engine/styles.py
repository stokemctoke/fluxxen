"""Prompt styles from config/styles.json. Each is a template that contains {prompt}."""

import json

from .models import CONFIG

STYLES = json.loads((CONFIG / "styles.json").read_text(encoding="utf-8"))


def in_order(styles):
    """Chosen styles in the file's order, so that the order of clicking makes no difference."""
    return tuple(name for name in STYLES if name in (styles or ()))


def apply_styles(prompt, styles):
    """The prompt with every chosen style wrapped round it."""
    for name in in_order(styles):
        prompt = STYLES[name].replace("{prompt}", prompt)
    return prompt
