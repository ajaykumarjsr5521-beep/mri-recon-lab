import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_requirement_has_a_test():
    spec = set(re.findall(r"^\| ([A-Z]+-\d+) \|", (ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8"), re.M))
    tests = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    assert spec and spec == set(re.findall(r'mark\.req\("([^"]+)"\)', tests))
