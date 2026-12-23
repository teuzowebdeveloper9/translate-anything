import pytest

from translate_anything.cli import collect, destination, main


def test_collect_and_destination(tmp_path):
    (tmp_path / "sub").mkdir()
    for n in ("a.md", "sub/b.docx", "c.exe", ".hidden.md"):
        (tmp_path / n).write_text("x")
    got = collect([tmp_path])
    assert [str(r) for _, r in got] == ["a.md", "sub/b.docx"]
    assert destination(got[1][1], got[1][0], "pt", tmp_path / "o", False) == tmp_path / "o/sub/b.pt.docx"
    assert destination(got[0][1], got[0][0], "pt", None, True) == tmp_path / "a.pt.md"


@pytest.mark.parametrize("argv, msg", [(["translate", "nope.pdf"], "não encontrado"), (["translate", "{t}/a.doc"], ".docx"),
                                       (["translate", "{t}/a.md", "-t", "xx"], "não suportado"), (["translate", "{t}/a.md", "-o", "{t}/a.md"], "sobrescreveria")])
def test_errors_are_clear_and_happen_before_any_upload(tmp_path, argv, msg):
    (tmp_path / "a.doc").write_text("x")
    (tmp_path / "a.md").write_text("x")
    with pytest.raises(SystemExit) as e:
        main([a.replace("{t}", str(tmp_path)) for a in argv])
    assert msg in str(e.value)


def test_inspect_formats_and_languages_run(tmp_path, capsys):
    (tmp_path / "a.md").write_text("# Hello world")
    assert main(["inspect", str(tmp_path), "--show", "1"]) == main(["formats"]) == main(["languages"]) == 0
    assert "Hello world" in capsys.readouterr().out
