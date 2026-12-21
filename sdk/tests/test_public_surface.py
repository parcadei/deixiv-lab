"""Release checks for all source modules and public artifacts."""

import ast
import hashlib
from graphlib import TopologicalSorter
from pathlib import Path

from test_atlas_and_stealth import _iter_public_files

ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = {
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "23bcd2d83d4c0f270640ec65cbeb61a1784856255c3c98dd25ec340453458348",
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29",
    "1e3bd9448dc9acaac82c80436f91c52c22ac52f27d52c06994d0fd1edfb375ff",
    "6037c4985ebae0908016bda441e857d9b0f00ccf38a7333d509ad5a63db6ab85",
    "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "a0134cabef32ad1705d22a3a3126d242e174c129176211c82f3ff7ab2e8f3388",
    "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
}


def test_public_substrings():
    for path in _iter_public_files(ROOT):
        if ".tldr-next" in path.parts:
            continue
        data = path.read_bytes().lower()
        for size in (4, 5, 6, 7, 8, 12, 13):
            for i in range(len(data) - size + 1):
                if hashlib.sha256(data[i : i + size]).hexdigest() in RESTRICTED:
                    raise AssertionError(f"Restricted substring in {path.name} at byte {i}")


def test_package_has_no_import_cycle():
    dag = TopologicalSorter()
    modules = list((ROOT / "src" / "glassbrain").glob("*.py"))
    for path in modules:
        name = "glassbrain" if path.stem == "__init__" else "glassbrain." + path.stem
        dag.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                deps = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                deps = [("glassbrain." if node.level else "") + (node.module or "")]
            else:
                continue
            dag.add(name, *(dep for dep in deps if dep.startswith("glassbrain")))
    assert len(list(dag.static_order())) == len(modules)
