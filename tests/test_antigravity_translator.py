import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from book_maker.cli import main, resolve_api_key, resolve_endpoint
from book_maker.session_context import HandoffReport
from book_maker.translator import FORMAT_DICT, LLM_FORMATS
from book_maker.translator.antigravity_translator import Antigravity, AntigravityError
from book_maker.translator.output_validation import TranslationContamination


def result(reply, cid="translation-123", status="SUCCESS"):
    return SimpleNamespace(
        stdout=json.dumps(
            {
                "event": "result",
                "result": {
                    "conversation_id": cid,
                    "status": status,
                    "response": reply,
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "cache_read_tokens": 1,
                    },
                },
            }
        )
    )


@pytest.fixture
def translator():
    client = Antigravity("", "Chinese")
    client.set_model_list(["gemini-example"])
    try:
        yield client
    finally:
        client.close()


def test_explicit_route_has_no_api_credentials(monkeypatch):
    assert FORMAT_DICT["antigravity"] is Antigravity
    assert "antigravity" in LLM_FORMATS
    monkeypatch.setenv("BBM_API_KEY", "unrelated")
    assert resolve_api_key("antigravity", None, None) == ""
    with pytest.raises(SystemExit):
        resolve_api_key("antigravity", "other", None)
    opts = SimpleNamespace(
        api_format="antigravity",
        api_base="",
        provider=None,
        key=None,
        model="gemini-example",
        model_list="",
    )
    assert resolve_endpoint(opts) == (["gemini-example"], "antigravity", ())
    for field, value in [
        ("model", ""),
        ("api_base", "https://unused.invalid"),
        ("provider", "other"),
        ("model_list", "one,two"),
    ]:
        with pytest.raises(SystemExit):
            resolve_endpoint(SimpleNamespace(**{**vars(opts), field: value}))


def test_session_stdin_isolation_and_usage(translator, monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    monkeypatch.setenv("BBM_AGY_USAGE_FILE", str(log))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    with patch(
        "subprocess.run",
        side_effect=[result("小雨"), result("skip", "classifier-123"), result("大雨")],
    ) as run:
        assert translator.translate("Light rain.") == "小雨"
        assert translator._chat_completion("Classify this.") == "skip"
        assert translator.translate("Heavy rain.") == "大雨"
    first, plan, second = run.call_args_list
    args = first.args[0]
    assert args[0] == "agy" and args[args.index("--model") + 1] == "gemini-example"
    assert "--conversation" not in args and "--conversation" not in plan.args[0]
    assert second.args[0][-2:] == ["--conversation", "translation-123"]
    assert (
        "--disable-slash-commands" in args
        and "--dangerously-skip-permissions" not in args
    )
    assert (
        "command(*)"
        in json.loads(args[args.index("--settings") + 1])["permissions"]["deny"]
    )
    assert "OPENAI_API_KEY" not in first.kwargs["env"]
    assert "Light rain." not in " ".join(args)
    assert "Light rain." in json.loads(first.kwargs["input"])["message"]["content"]
    assert translator.usage.prompt == 12 and translator.usage.requests == 3
    assert len(log.read_text().splitlines()) == 3 and "rain" not in log.read_text()


@pytest.mark.parametrize(
    "failure",
    [
        result("", status="ERROR"),
        result(""),
        result("x", cid="../bad"),
        SimpleNamespace(stdout="not json"),
        subprocess.TimeoutExpired("agy", 10),
    ],
)
def test_bad_turn_is_never_a_translation(translator, failure):
    with (
        patch("subprocess.run", side_effect=[failure]),
        pytest.raises(AntigravityError),
    ):
        translator.translate("The key")
    assert not translator._window_translations


def test_resume_uses_saved_handoff_and_rejects_changed_conversation(
    translator, tmp_path
):
    path = tmp_path / "handoff.md"
    HandoffReport(2, "The key is brass.").write_snapshot(path)
    assert translator.restore_session_handoff(path)
    translator.seed_checkpoint_context([("older source", "旧译")])
    with patch(
        "subprocess.run", side_effect=[result("铜钥匙"), result("错误", "other-123")]
    ) as run:
        translator.translate("The key")
        assert (
            "The key is brass."
            in json.loads(run.call_args.kwargs["input"])["message"]["content"]
        )
        with pytest.raises(AntigravityError):
            translator.translate("The door")
    assert translator._window_translations == ["铜钥匙"]


def test_legacy_cli_only_drops_the_unsupported_flag_before_translation(translator):
    legacy = subprocess.CalledProcessError(
        2,
        "agy",
        output="",
        stderr="flags provided but not defined: -no-server\nUsage of agy:",
    )
    with patch(
        "subprocess.run", side_effect=[legacy, result("小雨"), result("大雨")]
    ) as run:
        assert translator.translate("Light rain.") == "小雨"
        assert translator.translate("Heavy rain.") == "大雨"
    first, retry, following = run.call_args_list
    assert "--no-server" in first.args[0]
    assert retry.args[0] == [arg for arg in first.args[0] if arg != "--no-server"]
    assert retry.kwargs["input"] == first.kwargs["input"]
    assert "--no-server" not in following.args[0]
    assert following.args[0][-2:] == ["--conversation", "translation-123"]


@pytest.mark.parametrize("status, output", [(1, ""), (2, "started")])
def test_does_not_replay_an_ambiguous_cli_failure(translator, status, output):
    failure = subprocess.CalledProcessError(
        status,
        "agy",
        output=output,
        stderr="flags provided but not defined: -no-server\n",
    )
    with (
        patch("subprocess.run", side_effect=failure) as run,
        pytest.raises(AntigravityError),
    ):
        translator.translate("The key")
    assert run.call_count == 1


def test_contamination_stops_before_recording(translator):
    bad = (
        "译文。}]} Wait source last has opening Japanese quote and no close? It ends `"
    )
    with (
        patch("subprocess.run", return_value=result(bad)),
        pytest.raises(TranslationContamination),
    ):
        translator.translate("The key")
    assert not translator._window_translations


def test_epub_resume_reuses_translated_chapter(tmp_path, monkeypatch):
    from ebooklib import epub

    source = tmp_path / "book.epub"
    book = epub.EpubBook()
    book.set_identifier("resume-test")
    book.set_title("Test")
    book.set_language("en")
    for idx, text in enumerate(("Where is the key?", "Under the umbrella.")):
        chapter = epub.EpubHtml(uid=f"c{idx}", file_name=f"c{idx}.xhtml", title="Test")
        chapter.content = f"<html><body><p>{text}</p></body></html>"
        book.add_item(chapter)
        book.spine.append(chapter)
    book.toc = list(book.spine)
    book.add_item(epub.EpubNcx())
    epub.write_epub(str(source), book)
    args = [
        "bbook_maker",
        "--book_name",
        str(source),
        "--api_format",
        "antigravity",
        "--model",
        "gemini-example",
        "--plan-classify",
        "all",
        "--use_context",
        "session",
        "--language",
        "zh-hans",
        "--single_translate",
        "--no_disclosure",
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr("shutil.which", lambda binary: binary)
    with (
        patch(
            "subprocess.run",
            side_effect=[result("钥匙在哪？"), result("", status="ERROR")],
        ),
        pytest.raises(SystemExit),
    ):
        main()
    assert (tmp_path / ".book.temp.bin").is_file()
    assert not (tmp_path / "book_bilingual.epub").exists()
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    with patch("subprocess.run", return_value=result("在伞下。")) as run:
        main()
    assert run.call_count == 1
    prompt = json.loads(run.call_args.kwargs["input"])["message"]["content"]
    assert "Under the umbrella." in prompt
    assert '["Where is the key?", "钥匙在哪？"]' in prompt
    with ZipFile(tmp_path / "book_bilingual.epub") as output:
        assert "钥匙在哪？" in output.read("EPUB/c0.xhtml").decode()
        assert "在伞下。" in output.read("EPUB/c1.xhtml").decode()
