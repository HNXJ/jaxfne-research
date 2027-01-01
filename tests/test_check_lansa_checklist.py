
import scripts.check_lansa_checklist as cl


def test_live_checklist_passes():
    text = cl.CHECKLIST_PATH.read_text(encoding="utf-8")
    errors = cl.check_checklist_text(text)
    assert errors == [], f"Unexpected checklist errors: {errors}"


def test_planted_defect_fails():
    text = cl.CHECKLIST_PATH.read_text(encoding="utf-8")
    broken = text.replace("fix 37,", "fix 38,").replace("sum=13339/", "sum=13340/")
    errors = cl.check_checklist_text(broken)
    assert len(errors) == 2
    assert any("Disposition (primary):" in e for e in errors)
    assert any("Mean score:" in e for e in errors)
