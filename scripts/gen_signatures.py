"""Print every public function/class signature + first docstring line in nidra/ (used to keep
ARCHITECTURE.md §6 in sync with the code). Works now (stdlib ast only).

    python scripts/gen_signatures.py > /tmp/sigs.md
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path


def signatures(pkg: Path) -> str:
    out: list[str] = []
    for f in sorted(pkg.rglob("*.py")):
        tree = ast.parse(f.read_text())
        items = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                items.append(node)
                if isinstance(node, ast.ClassDef):
                    items += [n for n in node.body if isinstance(n, ast.FunctionDef)
                              and (not n.name.startswith("_") or n.name == "__init__")]
        if not items:
            continue
        out.append(f"\n### `{f.as_posix()}`\n")
        for n in items:
            if isinstance(n, ast.ClassDef):
                out.append(f"- **class `{n.name}`** — {(ast.get_docstring(n) or '').splitlines()[0] if ast.get_docstring(n) else ''}")
            else:
                ret = f" -> {ast.unparse(n.returns)}" if n.returns else ""
                doc = (ast.get_docstring(n) or "").strip().splitlines()
                out.append(f"- `{n.name}({ast.unparse(n.args)}){ret}` — {doc[0] if doc else ''}")
    return "\n".join(out)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nidra")
    print(signatures(root))
