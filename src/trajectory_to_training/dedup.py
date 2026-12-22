"""Duplicate detection: exact, and structural (same code shape, different names)."""

from __future__ import annotations

import ast

from .trajectory import Trajectory


class _Names(ast.NodeTransformer):
    """Rename every name, argument, function, class, and attribute to one placeholder."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg, node.annotation = "_", None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "_"
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = "_"
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = "_"
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = "_"
        return node


def structural_key(t: Trajectory) -> str:
    """The code with every name replaced, or the exact hash when the code does not parse.

    Docstrings and comments drop out with the parse, so two runs that differ only in
    names, comments, or formatting share a key.
    """
    try:
        tree = ast.parse(t.final_code)
    except (SyntaxError, ValueError):
        return "exact:" + t.code_hash()
    for node in ast.walk(tree):
        # These bindings are stored as strings, so visit_Name never sees them.
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            node.name = "_"
        elif isinstance(node, ast.MatchMapping) and node.rest:
            node.rest = "_"
        elif isinstance(node, ast.alias) and node.asname:
            node.asname = "_"  # Keep the actual import target.
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = ["_"] * len(node.names)
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return "ast:" + ast.dump(_Names().visit(tree))


def exact_key(t: Trajectory) -> str:
    return "exact:" + t.code_hash()


def keep_first(trajectories: list[Trajectory], key=exact_key) -> list[Trajectory]:
    """Drop every run whose key was already seen, keeping the first."""
    seen: set[str] = set()
    kept = []
    for t in trajectories:
        k = key(t)
        if k not in seen:
            seen.add(k)
            kept.append(t)
    return kept
