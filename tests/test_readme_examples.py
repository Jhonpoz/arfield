"""The code of the README and of the user guide is the code of ``examples/``.

Every Python block of either document preceded by ``<!-- example: path -->``
must appear, line for line and in one piece, in that file. The examples are
what gets run and linted; this test is what keeps the documents from drifting
away from them without anybody noticing.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"<!-- example: (\S+) -->\n```python\n(.*?)```", re.S)


DOCUMENTS = ("README.md", "docs/user_guide.md")


def blocks():
    return [
        block
        for document in DOCUMENTS
        for block in BLOCK.findall((ROOT / document).read_text(encoding="utf-8"))
    ]


def test_the_documents_point_at_every_example():
    named = {path for path, _ in blocks()}
    present = {f"examples/{p.name}" for p in (ROOT / "examples").glob("*.py")}
    assert named == present


@pytest.mark.parametrize(("path", "code"), blocks())
def test_each_block_is_in_its_example(path, code):
    """Import lines may sit at the top of the file instead of in the block."""
    source = (ROOT / path).read_text(encoding="utf-8")
    imports = [
        line for line in code.splitlines() if line.startswith(("import ", "from "))
    ]
    for line in imports:
        assert line in source.splitlines(), (path, line)
    body = "\n".join(
        line for line in code.splitlines() if not line.startswith(("import ", "from "))
    ).strip()
    assert body in source, path
