"""The anti-loop guard stops runaway repetition without cutting ordinary lists.

It collapses paths and quoted strings so a tool-call flood that only changes its
argument still reads as periodic -- which also turned a model listing the files
of a 480K-token prompt ("codai/admin/auth.py, codai/admin/routes.py, ...") into a
short "codai/, " unit repeated, and stopped it at token 160 (2026-11-27).
"""
from codai.api.text import _detect_runaway_repetition as runaway

PREFIX = "I need to search the provided code. The provided code includes many files: "


def test_a_list_of_different_paths_is_not_a_loop():
    paths = ", ".join(f"codai/{d}/{n}.py" for d in ("admin", "api", "backends", "models")
                      for n in ("auth", "routes", "worker", "manager", "config", "text"))
    assert not runaway(PREFIX + paths + ", ")


def test_a_list_of_different_files_with_a_shared_dir_is_not_a_loop():
    files = ", ".join(f"/storage/coderai/tests/test_{i}_thing.py" for i in range(40))
    assert not runaway(PREFIX + files)


import pytest


@pytest.mark.parametrize("call", [
    '<function=read_file>\n<parameter=path>\n/src/f%d.py\n</parameter>\n</function>\n',
    '<tool_call>\n{"name": "read_file", "arguments": {"path": "/src/f%d.py"}}\n</tool_call>\n',
    '{"path": "/src/dir%d/file.py"}, ',
])
def test_a_flood_that_only_changes_its_argument_is_still_a_loop(call):
    """The shapes the guard was written for, each caught before this change too."""
    assert runaway("".join(call % i for i in range(25)))


def test_a_verbatim_short_loop_is_still_a_loop():
    assert runaway("ok, " + "the the the the " * 60)


def test_ordinary_prose_is_not_a_loop():
    text = ("The function checks whether the path names a repo on the Hub. If it does, "
            "the seed keeps it whole; otherwise a local file is cut to its basename so "
            "the pod resolves it against its own cache. ") * 4
    assert not runaway(text[:1200])
