from kinetic import media
from kinetic.media import Desktop


def test_dry_run_notification_prints_but_does_not_send(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(media, "_fire", lambda *args: calls.append(args))
    Desktop(dry_run=True).notify("test")
    assert capsys.readouterr().out == "test\n"
    assert calls == []
