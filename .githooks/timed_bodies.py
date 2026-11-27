#!/usr/bin/env python3
"""Rejects transfers, uploads, missing device synchronizes and per-call allocations in timed bodies.

Usage: timed_bodies.py <path>... reads each staged blob through `git show :<path>`, or the working file
with `--worktree`. A timed body is the callable a timer takes, never the timer's other arguments. An
allocation an API forces passes with a `# timed: <API> allocates ...` or `// timed: ...` marker on its
line; transfers, uploads and missing synchronizes have no escape.
"""

import ast
import re
import subprocess
import sys

# The repository's timers: Python calls whose first argument is timed, and Rust calls whose closure is.
PYTHON_TIMERS = {"measure_average_duration"}
RUST_TIMERS = re.compile(r"\b(?:bencher|bench)\.iter\(")
# Rounds handed to the timer through the GPU suites' dictionaries: nested `*_round` defs and the
# lambdas stored as values, or first tuple elements, of `rounds[...]` and returned dictionaries.
PYTHON_ROUND_SUFFIX = "_round"

MARKER = re.compile(r"(#|//) timed: \S.* allocates\b")

PYTHON_TRANSFERS = {
    "to_arrow",
    "to_pandas",
    "to_numpy",
    "to_pylist",
    "tolist",
    "asnumpy",
    "cpu",
    "numpy",
    "from_dlpack",
    "item",
}
PYTHON_UPLOADS = {
    ("cudf", "Series"),
    ("cudf", "concat"),
    ("cp", "asarray"),
    ("cupy", "asarray"),
    ("cp", "array"),
    ("cupy", "array"),
    ("torch", "tensor"),
    ("mx", "array"),
}
PYTHON_ALLOCATORS = {
    ("np", "empty"),
    ("np", "zeros"),
    ("np", "array"),
    ("np", "asarray"),
    ("numpy", "empty"),
    ("numpy", "zeros"),
    ("numpy", "array"),
    ("numpy", "asarray"),
}
PYTHON_PER_CALL_CONTEXTS = {"no_grad", "sdpa_kernel"}
PYTHON_DEVICE = re.compile(
    r"\b(?:cp|cuml|mx)\.|\b(?:cupy|cudf)\w*|\w*series\b|\bstream=|\btorch\.(?:cuda|mps)\b|\.cuda\(|[\"']cuda"
)
PYTHON_SYNCS = {"synchronize", "deviceSynchronize"}

RUST_TRANSFERS = re.compile(r"\b(?:dtoh|htod|clone_dtoh|memcpy_dtov|sync_reclaim)\b")
RUST_UPLOADS = re.compile(r"\bcopy_in\(|\bUnifiedAllocator::new\b|\balloc_zeros\b")
RUST_ALLOCATIONS = re.compile(
    r"\.to_vec\(|\.collect\b|\bvec!|\.to_string\(|\.to_owned\(|\bformat!|::zeros\(|\bfrom_vec\b|\bBox::new\b"
    r"|\.extend_from_slice\(|\.dot\(&[^()]*(?:\([^()]*\))*[^()]*\.t\(\)\)|&[\w.]+(?:\(\))? [*-] &|\bCrypter::new\b"
    r"|\bmean_length\("
)
RUST_DEVICE = re.compile(r"\b(?:cublas\w*|hipblas\w*|\w*gemm\.launch|device|stream|mps\w*|command_buffer)\b")
RUST_SYNCS = re.compile(r"\bsynchronize\(\)|\bwaitUntilCompleted\b|\.scope\(")


def read(path: str, worktree: bool) -> str:
    if worktree:
        with open(path, encoding="utf-8") as file:
            return file.read()
    return subprocess.run(["git", "show", f":{path}"], check=True, capture_output=True, text=True).stdout


def marked(lines: list[str], first: int, last: int) -> bool:
    return any(MARKER.search(lines[line - 1]) for line in range(first, last + 1))


def dotted(node: ast.AST) -> tuple[str, str] | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id, node.attr
    return None


def python_timed(tree: ast.Module) -> list[ast.AST]:
    """Every timed callable of a module: timer arguments resolved through lambdas, local and module-level
    defs, assigned lambdas and `functools.partial`, plus the GPU suites' rounds."""
    scopes: dict[ast.AST, dict[str, list[ast.AST]]] = {}
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            names = scopes.setdefault(node, {})
            for child in ast.walk(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child is not node:
                    names.setdefault(child.name, []).append(child)
                elif isinstance(child, ast.Assign) and isinstance(child.value, ast.Lambda):
                    for target in child.targets:
                        if isinstance(target, ast.Name):
                            names.setdefault(target.id, []).append(child.value)

    def enclosing(node: ast.AST) -> list[ast.AST]:
        chain = []
        while node in parents:
            node = parents[node]
            if node in scopes:
                chain.append(node)
        return chain

    def resolve(argument: ast.AST, site: ast.AST) -> list[ast.AST]:
        if isinstance(argument, ast.Lambda):
            return [argument]
        if (
            isinstance(argument, ast.Call)
            and getattr(argument.func, "attr", getattr(argument.func, "id", "")) == "partial"
        ):
            return resolve(argument.args[0], site) if argument.args else []
        if isinstance(argument, ast.Name):
            for scope in enclosing(site):
                if argument.id in scopes[scope]:
                    return scopes[scope][argument.id]
        return []

    timed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in PYTHON_TIMERS:
                timed += resolve(node.args[0], node)
        nested = not isinstance(parents.get(node), ast.Module)
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.endswith(PYTHON_ROUND_SUFFIX)
            and nested
        ):
            timed.append(node)
        if isinstance(node, ast.Lambda):
            holder = parents.get(node)
            if isinstance(holder, ast.Tuple) and holder.elts[0] is node:
                holder = parents.get(holder)
            stored = isinstance(holder, ast.Assign) and any(
                isinstance(target, ast.Subscript) and getattr(target.value, "id", "") == "rounds"
                for target in holder.targets
            )
            returned = isinstance(holder, (ast.Dict, ast.DictComp)) and isinstance(parents.get(holder), ast.Return)
            if stored or returned:
                timed.append(node)
    unique = {id(node): node for node in timed}
    return list(unique.values())


def check_python(path: str, source: str) -> list[str]:
    lines = source.splitlines()
    findings = []
    for body in python_timed(ast.parse(source, path)):
        text = ast.get_source_segment(source, body) or ""
        device = PYTHON_DEVICE.search(text) or (path.startswith("devices/") and "torch." in text)

        def report(node: ast.AST, rule: str, escapable: bool = False) -> None:
            if escapable and marked(lines, node.lineno, node.end_lineno or node.lineno):
                return
            findings.append(f"{path}:{node.lineno}: {rule}: {lines[node.lineno - 1].strip()}")

        synchronized = False
        for node in ast.walk(body):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                pair = dotted(node.func)
                if name in PYTHON_SYNCS or pair == ("mx", "eval"):
                    synchronized = True
                if isinstance(node.func, ast.Attribute) and name in PYTHON_TRANSFERS:
                    report(node, f"transfer `.{name}()` in a timed body")
                elif isinstance(node.func, ast.Attribute) and name == "get" and not node.args and not node.keywords:
                    report(node, "transfer `.get()` in a timed body")
                elif device and isinstance(node.func, ast.Name) and name in ("int", "float", "bool"):
                    report(node, f"transfer `{name}(...)` of a device result in a timed body")
                elif device and name in ("sum", "max", "min", "mean") and not node.args and not node.keywords:
                    report(node, f"transfer `.{name}()` of a device result in a timed body")
                elif pair in PYTHON_UPLOADS:
                    report(node, f"upload `{'.'.join(pair)}(...)` in a timed body")
                elif name == "to" and (
                    any("device" in ast.unparse(argument) or "cuda" in ast.unparse(argument) for argument in node.args)
                    or any(keyword.arg == "device" for keyword in node.keywords)
                ):
                    report(node, "upload `.to(device)` in a timed body")
                elif pair in PYTHON_ALLOCATORS:
                    report(node, f"allocation `{'.'.join(pair)}(...)` in a timed body", True)
                elif isinstance(node.func, ast.Name) and name in ("list", "bytes"):
                    report(node, f"allocation `{name}(...)` in a timed body", True)
                elif isinstance(node.func, ast.Attribute) and name == "copy":
                    report(node, "allocation `.copy()` in a timed body", True)
                elif name == "matmul" and not any(keyword.arg == "out" for keyword in node.keywords):
                    report(node, "allocation `matmul` without `out=` in a timed body", True)
            elif isinstance(node, ast.Attribute) and node.attr == "values_host":
                report(node, "transfer `.values_host` in a timed body")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                report(node, "allocation `@` without `out=` in a timed body", True)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    called = item.context_expr.func if isinstance(item.context_expr, ast.Call) else None
                    name = getattr(called, "attr", getattr(called, "id", ""))
                    if name in PYTHON_PER_CALL_CONTEXTS:
                        report(item.context_expr, f"context `{name}` entered per call in a timed body", True)
        if device and not synchronized:
            findings.append(f"{path}:{body.lineno}: device work without a synchronize in a timed body")
    return findings


def balanced(source: str, opening: int) -> int:
    """The index just past the bracket closing the one at `opening`, skipping strings and comments."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack, index = [], opening
    while index < len(source):
        character = source[index]
        if source.startswith("//", index):
            index = source.find("\n", index)
            if index < 0:
                return len(source)
            continue
        if character == '"':
            index += 1
            while index < len(source) and source[index] != '"':
                index += 2 if source[index] == "\\" else 1
        elif character in pairs:
            stack.append(pairs[character])
        elif stack and character == stack[-1]:
            stack.pop()
            if not stack:
                return index + 1
        index += 1
    return len(source)


def rust_closures(source: str, before: int) -> dict[str, tuple[int, int]]:
    """The spans of the local closures bound with `let` before `before`, the nearest binding winning."""
    closures = {}
    for found in re.finditer(r"\blet\s+(\w+)\s*=\s*(?:move\s*)?\|", source[:before]):
        start = found.end() - 1
        end = source.find("|", start + 1) + 1
        body = re.match(r"\s*(?:->\s*[^{]+)?", source[end:])
        head = end + body.end()
        stop = balanced(source, head) if source[head : head + 1] == "{" else source.find(";", head)
        closures[found.group(1)] = (start, stop)
    return closures


def check_rust(path: str, source: str) -> list[str]:
    lines = source.splitlines()
    findings = []

    def line_of(index: int) -> int:
        return source.count("\n", 0, index) + 1

    for timer in RUST_TIMERS.finditer(source):
        opening = timer.end() - 1
        spans = [(opening, balanced(source, opening))]
        closures = rust_closures(source, timer.start())
        for name in set(re.findall(r"\b(\w+)\(", source[spans[0][0] : spans[0][1]])):
            if name in closures:
                spans.append(closures[name])
        text = "".join(source[start:end] for start, end in spans)
        for start, end in spans:
            segment = source[start:end]
            for rule, pattern, escapable in (
                ("transfer", RUST_TRANSFERS, False),
                ("upload", RUST_UPLOADS, False),
                ("allocation", RUST_ALLOCATIONS, True),
            ):
                for found in pattern.finditer(segment):
                    line = line_of(start + found.start())
                    if escapable and MARKER.search(lines[line - 1]):
                        continue
                    findings.append(
                        f"{path}:{line}: {rule} `{found.group(0)}` in a timed body: {lines[line - 1].strip()}"
                    )
        if RUST_DEVICE.search(text) and not RUST_SYNCS.search(text):
            line = line_of(opening)
            findings.append(
                f"{path}:{line}: device work without a synchronize in a timed body: {lines[line - 1].strip()}"
            )
    return sorted(set(findings), key=lambda finding: (finding.split(":")[0], int(finding.split(":")[1])))


def main(arguments: list[str]) -> int:
    worktree = "--worktree" in arguments
    findings = []
    for path in (argument for argument in arguments if argument != "--worktree"):
        source = read(path, worktree)
        findings += check_python(path, source) if path.endswith(".py") else check_rust(path, source)
    if findings:
        print("pre-commit: a timed body holds work beyond the call under test and its device synchronize;")
        print("            mark an allocation the API forces with `# timed: <API> allocates ...` on its line:")
        print("\n".join(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
