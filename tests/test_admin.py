from credcheck import admin
from credcheck.web.db import Database


def test_corrections_and_hiding(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    db = Database(tmp_path)
    db.queue_arxiv("2501.00001", 5)
    db.add_correction("2501.00001", "Table 3 has it.", "")
    db.add_spend(0.02)
    assert admin.main(["corrections"]) == 0 and "Table 3 has it." in capsys.readouterr().out
    assert admin.main(["done", "1"]) == 0 and not db.open_corrections()
    assert admin.main(["hide", "2501.00001"]) == 0 and db.get("2501.00001")["hidden"]
    assert admin.main(["hide", "nothing"]) == 1
    assert admin.main(["stats"]) == 0 and "$0.020" in capsys.readouterr().out
