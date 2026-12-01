import zipfile

from judge.b0 import (
    Chunk,
    bm25,
    chunks_of,
    docx_text,
    notebook_text,
    pick,
    verify,
    words,
)


def test_bm25_prefers_matching_chunk():
    docs = [words("глоссарий команды термины"), words("ci workflow pytest")]
    s = bm25(words("глоссарий терминов команды"), docs)
    assert s[0] > s[1]


def test_pick_skips_unrelated(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "glossary.md").write_text("# Глоссарий\nТермин: сдача\n")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    chunks = chunks_of(tmp_path)
    assert [c.path for c in chunks] == ["docs/glossary.md"]
    got = pick(chunks, {"text": "есть глоссарий", "check": {"find": "глоссарий"}})
    assert got and got[0].path == "docs/glossary.md"


def test_notebook_text():
    nb = '{"cells": [{"source": ["a = 1\\n"]}, {"source": ["# Вывод"]}]}'
    assert "a = 1" in notebook_text(nb) and "# Вывод" in notebook_text(nb)


def test_closed_needs_real_quote():
    picked = [Chunk("README.md", 1, "Метрика North Star: 30 активных команд")]
    ok = {"state": "closed", "quotes": [{"chunk": 1, "text": "North Star: 30"}]}
    fake = {"state": "closed", "quotes": [{"chunk": 1, "text": "нет такой строки"}]}
    assert verify(ok, picked) == "closed"
    assert verify(fake, picked) == "unsure"
    assert verify({"state": "open"}, picked) == "open"
    assert verify({}, picked) == "unsure"


def test_docx_paragraphs(tmp_path):
    path = tmp_path / "work.docx"
    body = (
        "<w:document><w:body><w:p><w:r><w:t>Введение</w:t></w:r></w:p>"
        '<w:p><w:r><w:t xml:space="preserve">Источник </w:t></w:r>'
        "<w:r><w:t>[1]</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", body)
    assert docx_text(path) == "Введение\nИсточник [1]"
    assert [c.path for c in chunks_of(tmp_path)] == ["work.docx"]
