"""Person names for the album rules come from an untracked config file (#44)."""
import logging
from pathlib import Path
from unittest.mock import Mock

import persons

EXAMPLE = Path(__file__).resolve().parent.parent / "metadata" / "persons_config.example.json"


def test_example_file_loads():
    owner, band, pets = persons.load_config(EXAMPLE, logging.getLogger("test"))
    assert owner == "Owner Name"
    assert "Band Member A" in band
    assert "Pet A" in pets


def test_missing_file_warns_and_falls_back_to_empty(tmp_path):
    log = Mock()
    assert persons.load_config(tmp_path / "persons_config.json", log) == ("", set(), set())
    log.warning.assert_called_once()
