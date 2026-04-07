from typing import Iterable, List


def build_class_prompts(labels: Iterable[str], template: str) -> List[str]:
    return [template.format(label=label.replace("_", " ")) for label in labels]
