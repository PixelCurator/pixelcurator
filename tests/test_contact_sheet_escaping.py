"""Escaping of Photos-derived names in the generated contact-sheet HTML/JS (#69).

04_contact_sheets.py is a script (no importable render function), so these
tests run it against a synthetic PIXEL_ROOT whose album names contain quotes,
angle brackets, ampersands and a </script> sequence, then inspect the output.
"""
import csv
import os
import re
import subprocess
import sys
from html.parser import HTMLParser

import pytest

from tests.conftest import REPO_ROOT, TEST_UUIDS, make_pixel_root

NASTY = [
    "O'Brien",
    'Say "Hi"',
    "a<b>c",
    "Tom & Jerry",
    "x</script><img src=x onerror=alert(1)>",
    "all ' \" < > & </script>",
]
# Quote-bearing -unsure sibling exercises the toggle / unsure-row path too.
UNSURE = "O'Brien-unsure"


class _Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.attrs = []  # (tag, attrs dict)
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.attrs.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def _parse(doc):
    p = _Collect()
    p.feed(doc)
    return p


@pytest.fixture(scope="module")
def review(tmp_path_factory):
    root = make_pixel_root(tmp_path_factory.mktemp("sheets_root"))
    albums = NASTY + [UNSURE]
    with (root / "metadata" / "assignments.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uuid", "album", "confidence", "source"])
        for i, name in enumerate(albums):
            w.writerow([TEST_UUIDS[i % 4], name, "0.9", "retrain"])
    # make_pixel_root's inventory only has 4 uuids; that is enough, albums may
    # share photos for rendering purposes.
    env = dict(os.environ, PIXEL_ROOT=str(root))
    r = subprocess.run([sys.executable, str(REPO_ROOT / "04_contact_sheets.py")],
                       cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return root / "review"


@pytest.fixture(scope="module")
def index_html(review):
    return (review / "index.html").read_text()


def test_no_inline_name_handlers(index_html):
    assert "startRename('" not in index_html
    assert "startMerge('" not in index_html
    assert "toggleUnsure('" not in index_html
    assert not re.search(r'onclick="(startRename|startMerge|toggleUnsure)', index_html)


def test_names_not_raw_in_html(index_html):
    assert "<img src=x" not in index_html
    assert "onerror=alert(1)>" not in index_html
    assert "a<b>c" not in index_html
    for name in NASTY:
        assert name not in index_html, f"raw name leaked: {name!r}"


def test_names_in_data_attributes_roundtrip(index_html):
    p = _parse(index_html)
    got = {a["data-album"] for tag, a in p.attrs if tag == "button" and "data-album" in a}
    for name in NASTY:
        assert name in got, f"{name!r} missing from data-album"
    # Rename + merge button per main album
    for cls in ("rename-btn", "merge-btn"):
        n = sum(1 for tag, a in p.attrs if tag == "button" and a.get("class") == cls)
        assert n == len(NASTY)


def test_raw_attribute_is_entity_escaped(index_html):
    # Quote characters must be entity-escaped inside the attribute value.
    assert 'data-album="O&#x27;Brien"' in index_html
    assert 'data-album="Say &quot;Hi&quot;"' in index_html
    assert 'data-album="a&lt;b&gt;c"' in index_html
    assert 'data-album="Tom &amp; Jerry"' in index_html


def test_hrefs_escaped(index_html):
    # raw (undecoded) href values carry no markup characters
    for m in re.finditer(r'<a href="([^"]*)"', index_html):
        assert "<" not in m.group(1) and ">" not in m.group(1)
    assert 'href="a%3Cb%3Ec.html"' in index_html
    assert 'href="Say_%22Hi%22.html"' in index_html


def test_index_js_uses_dom_apis(index_html):
    start = index_html.index("function startMerge(")
    end = index_html.index("async function doMerge(")
    merge_js = index_html[start:end]
    assert "innerHTML" not in merge_js
    assert "new Option(" in merge_js
    assert "dataset.album" in index_html


def test_album_pages_js_and_title(review):
    page = (review / "O'Brien.html").read_text()
    assert "<title>O&#x27;Brien</title>" in page
    # the touched JS paths build DOM nodes instead of interpolating names
    assert "${s.album}" not in page
    assert "cell.innerHTML" not in page
    assert "info.textContent = s.album" in page
    assert "onclick=\"trashOne(this.dataset.uuid,event)\"" in page
    assert "trashOne('" not in page.split("<script>", 1)[-1].split("async function trashOne")[0]


def test_inbox_batch_select_uses_option(index_html):
    assert "new Option(a, a)" in index_html
    assert "<option value=\"${{a}}\">" not in index_html
    assert "<option value=\"${a}\">" not in index_html


def test_merge_button_flags_albums_with_an_unsure_sibling(index_html):
    """The merge dialog reads data-has-unsure instead of rebuilding the unsure
    row id with a second, differently-sanitising JavaScript copy (#83)."""
    buttons = {a["data-album"]: a for t, a in _parse(index_html).attrs
               if t == "button" and "merge-btn" in a.get("class", "")}
    assert buttons["O'Brien"].get("data-has-unsure") == "1"
    assert "data-has-unsure" not in buttons["a<b>c"]
    assert "getElementById('ur-'" not in index_html
