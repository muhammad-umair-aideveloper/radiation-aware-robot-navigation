"""Generate API reference documentation from core module docstrings."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_PATH = ROOT / "API_REFERENCE.md"
BASELINE_PATH = ROOT / "config" / "docstring_baseline.json"

CORE_MODULES = [
    "src.environment",
    "src.planners",
    "src.estimators",
    "src.online_sim",
    "src.measurement_patterns",
    "src.survey",
    "src.shielding",
    "src.geiger_model",
    "src.radiation_physics",
    "src.dp_reference",
    "src.layouts",
    "src.sensors",
    "src.metrics",
    "src.reward_config",
    "src.nn",
    "src.dqn_agent",
    "src.sensor_env",
    "src.sensor_pairs",
]


def collect_api_data() -> tuple[list[dict], list[str]]:
    modules_data = []
    undocumented = []

    for modname in CORE_MODULES:
        mod = importlib.import_module(modname)
        mod_doc = inspect.getdoc(mod) or ""
        mod_summary = mod_doc.split("\n\n")[0].strip() if mod_doc else ""

        items = []
        for name, obj in sorted(inspect.getmembers(mod), key=lambda x: x[0]):
            if name.startswith("_"):
                continue
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and getattr(obj, "__module__", None) == modname:
                doc = inspect.getdoc(obj)
                if not doc or not doc.strip():
                    undocumented.append(f"{modname}.{name}")
                    summary = "No docstring provided."
                else:
                    summary = doc.split("\n\n")[0].strip().replace("\n", " ")

                try:
                    sig = str(inspect.signature(obj))
                except (ValueError, TypeError):
                    sig = "(...)"

                kind = "class" if inspect.isclass(obj) else "def"
                items.append({
                    "name": name,
                    "kind": kind,
                    "signature": sig,
                    "summary": summary,
                })

        modules_data.append({
            "module": modname,
            "summary": mod_summary,
            "items": items,
        })

    return modules_data, undocumented


def generate_markdown(modules_data: list[dict], undocumented_count: int) -> str:
    lines = [
        "# API Reference",
        "",
        "This document is automatically generated from the docstrings and signatures of core library modules.",
        f"Public core functions and classes without a docstring: {undocumented_count}.",
        "",
        "## Table of Contents",
        "",
    ]

    for mod in modules_data:
        mod_link = mod["module"].replace(".", "")
        lines.append(f"- [{mod['module']}](#{mod_link})")

    lines.append("")

    for mod in modules_data:
        lines.append(f"## {mod['module']}")
        if mod["summary"]:
            lines.append(f"*{mod['summary']}*")
        lines.append("")

        for item in mod["items"]:
            lines.append(f"### `{item['name']}`")
            lines.append("")
            lines.append("```python")
            lines.append(f"{item['kind']} {item['name']}{item['signature']}")
            lines.append("```")
            lines.append("")
            lines.append(item["summary"])
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    modules_data, undocumented = collect_api_data()
    md_content = generate_markdown(modules_data, len(undocumented))
    OUTPUT_PATH.write_text(md_content, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH.name} ({len(modules_data)} modules, {len(undocumented)} undocumented items)")
    return len(undocumented)


if __name__ == "__main__":
    sys.exit(0 if main() >= 0 else 1)
