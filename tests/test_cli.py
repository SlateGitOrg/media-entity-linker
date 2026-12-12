import json
import re

from media_entity_linker.cli import main


def squash(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text).strip()


def test_gen_train_calibrate_evaluate_screen(data_dir, capsys, tmp_path):
    assert main(["train", "--data", str(data_dir)]) == 0
    assert "log_prior" in capsys.readouterr().out
    assert main(["calibrate", "--data", str(data_dir), "--far", "0.02"]) == 0
    out = squash(capsys.readouterr().out)
    assert "false-attribution budget 0.020" in out and "tau =" in out
    model = json.loads((data_dir / "model.json").read_text())
    assert 0.0 < model["tau"] < 1.0 and model["calibration"]["budget"] == 0.02

    assert main(["evaluate", "--data", str(data_dir)]) == 0
    report = squash(capsys.readouterr().out)
    assert "split: test" in report
    assert "prior-only" in report and "full model" in report
    assert "false attr." in report and "hard acc" in report

    out_file = tmp_path / "alerts.jsonl"
    articles = str(data_dir / "articles.jsonl")
    args = ["screen", articles, "--data", str(data_dir), "--split", "test"]
    assert main([*args, "--out", str(out_file)]) == 0
    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert rows and all(r["evidence"] for r in rows)
    assert [r["company_id"] for r in rows] == sorted(r["company_id"] for r in rows)
    assert main([*args, "--limit", "20"]) == 0
    limited = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert len(limited) <= len(rows)


def test_screen_without_a_model_explains_what_to_do(tmp_path):
    import pytest

    from media_entity_linker.dataset import write_dataset
    from media_entity_linker.synth import generate

    data = generate()
    write_dataset(tmp_path, data.kb, data.link_rows, data.articles[:30])
    with pytest.raises(SystemExit) as exc:
        main(["screen", str(tmp_path / "articles.jsonl"), "--data", str(tmp_path)])
    assert "train" in str(exc.value)


def test_evaluate_after_train_alone_warns_that_tau_is_uncalibrated(tmp_path, capsys):
    from media_entity_linker.dataset import write_dataset
    from media_entity_linker.synth import generate

    data = generate()
    write_dataset(tmp_path, data.kb, data.link_rows, data.articles)
    assert main(["train", "--data", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["evaluate", "--data", str(tmp_path), "--split", "train"]) == 0
    captured = capsys.readouterr()
    assert "no calibrated threshold" in squash(captured.err)
    assert "tau: 0.5000" in squash(captured.out)
