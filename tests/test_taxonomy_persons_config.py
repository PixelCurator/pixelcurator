"""Person names for 06_taxonomy.py come from an untracked config file (#44).

The script runs the whole stage on import and needs torch, so only the loader
function is compiled out of its source.
"""
import ast
import json
import logging
from pathlib import Path
from unittest.mock import Mock

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "metadata" / "persons_config.example.json"


def _loader():
    tree = ast.parse((REPO / "06_taxonomy.py").read_text(encoding="utf-8"))
    func = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "load_persons_config")
    namespace = {"json": json}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "06_taxonomy.py", "exec"), namespace)
    return namespace["load_persons_config"]


def test_example_file_loads():
    owner, band, pets = _loader()(EXAMPLE, logging.getLogger("test"))
    assert owner == "Owner Name"
    assert "Band Member A" in band
    assert "Pet A" in pets


def test_missing_file_warns_and_falls_back_to_empty(tmp_path):
    log = Mock()
    assert _loader()(tmp_path / "persons_config.json", log) == ("", set(), set())
    log.warning.assert_called_once()
