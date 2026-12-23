"""Fill the README's generated blocks from results.json.

A block sits between `<!-- results:NAME:start -->` and `<!-- results:NAME:end -->`.
"""

import re


def _raw_file(results: dict) -> str:
    raw = results["raw_file"]
    return (
        "| Raw file | Size (bytes) | SHA-256 |\n|---|---:|---|\n"
        f"| `{raw['name']}` | {raw['bytes']:,} | `{raw['sha256'][:16]}…` |"
    )


RENDERERS = {"raw_file": _raw_file}

_BLOCK = re.compile(
    r"(<!-- results:(?P<name>\w+):start -->\n).*?(<!-- results:(?P=name):end -->)", re.DOTALL
)


def render(readme: str, results: dict) -> str:
    """Raises KeyError if a block has no renderer or its results do not exist yet."""
    return _BLOCK.sub(lambda m: f"{m[1]}{RENDERERS[m['name']](results)}\n{m[3]}", readme)
