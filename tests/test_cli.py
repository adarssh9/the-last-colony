from colony.cli import main


def test_record_intervene_replay_and_fork(tmp_path, capsys):
    db = str(tmp_path / "colony.db")
    main(["--db", db, "run", "--sols", "0.5", "--offline"])
    out = capsys.readouterr().out
    assert "Kai" in out and "thinks" in out

    main(["--db", db, "intervene", "whisper", "--to", "mira", "--text", "Kai is skimming power"])
    assert "a voice, to Mira" in capsys.readouterr().out

    main(["--db", db, "replay", "--sol", "214"])
    assert "no model calls" in capsys.readouterr().out

    main(["--db", db, "fork", "--sol", "214", "--name", "what-if"])
    main(["--db", db, "timelines"])
    assert "what-if from main" in capsys.readouterr().out
