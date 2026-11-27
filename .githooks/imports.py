#!/usr/bin/env python3
"""Rejects Python imports inside functions and Rust imports that skip the crate aliases or sit in function bodies.

Usage: imports.py <path>... reads each staged blob through `git show :<path>`, or the working file with
`--worktree`, and prints `path:line: rule` for every finding.
"""

import ast
import re
import subprocess
import sys

PYTHON_RULE = "import at the top of the module, guarding an optional library with `try: ... except ImportError`"
CRATE_RULE = "reach {crate} through `use {crate} as {alias};` and `{alias}::Name` paths, never item imports"
FUNCTION_RULE = "move the `use` out of the function body to its module scope"

RUST_ALIASES = {"numkong": "nk", "forkunion": "fu"}
RUST_TOKEN = re.compile(r"""//[^\n]*|/\*.*?\*/|r(#*)".*?"\1|b?"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""", re.DOTALL)
RUST_USE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?[ \t]+)?use[ \t]+(?:::)?(\w+)(::\w+)?")


def read(path: str, worktree: bool) -> str:
    if worktree:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    return subprocess.run(["git", "show", f":{path}"], check=True, capture_output=True, text=True).stdout


def check_python(path: str, source: str) -> list[str]:
    findings = []
    tree = ast.parse(source)
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            findings += [
                f"{path}:{node.lineno}: {PYTHON_RULE}"
                for node in ast.walk(function)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
    return sorted(set(findings), key=lambda finding: int(finding.split(":")[1]))


def mask_rust(source: str) -> str:
    return RUST_TOKEN.sub(lambda match: re.sub(r"[^\n]", " ", match.group(0)), source)


def check_rust(path: str, source: str) -> list[str]:
    code = mask_rust(source)
    findings = []
    stack, begin, nested = [], 0, 0
    for position, character in enumerate(code):
        if character not in "{};":
            continue
        statement = code[begin:position]
        if nested or (character == "{" and RUST_USE.match(re.sub(r"^(\s*#\[[^\]]*\])*", "", statement))):
            nested += {"{": 1, "}": -1}.get(character, 0)
            continue
        if character == "{":
            stack.append(re.search(r"\bfn\b", statement) is not None)
        elif character == "}":
            stack and stack.pop()
        else:
            use = RUST_USE.match(re.sub(r"^(\s*#\[[^\]]*\])*", "", statement))
            if use:
                line = code.count("\n", 0, begin + len(statement) - len(statement.lstrip())) + 1
                line += len(re.match(r"(\s*#\[[^\]]*\])*", statement).group(0).strip().splitlines())
                root, tail = use.group(1), use.group(2)
                if any(stack):
                    findings.append((line, FUNCTION_RULE))
                for crate, alias in RUST_ALIASES.items():
                    if (root == crate and not re.fullmatch(rf"\s*use\s+{crate}\s+as\s+{alias}\s*", use.string)) or (
                        root == alias and tail != "::prelude"
                    ):
                        findings.append((line, CRATE_RULE.format(crate=crate, alias=alias)))
        begin = position + 1
    return [f"{path}:{line}: {rule}" for line, rule in sorted(set(findings))]


def main(arguments: list[str]) -> int:
    worktree = "--worktree" in arguments
    findings = []
    for path in (argument for argument in arguments if argument != "--worktree"):
        source = read(path, worktree)
        if path.endswith(".py"):
            findings += check_python(path, source)
        elif path.endswith(".rs"):
            findings += check_rust(path, source)
    if findings:
        print("\n".join(findings[:20]))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
