import pytest

from zonepick.web.workbench import filtered_evaluation_rows


def test_filter_before_page_preserves_zero_and_stable_ties():
    rows = [dict(zone="FL", scene_id=f"val-{i:06d}", score=value)
            for i, value in enumerate([None, 0, -1, 0, 3, float("nan")])]
    rows.append(dict(zone="FR", scene_id="val-000000", score=5))
    assert filtered_evaluation_rows(rows, "FL", "val", "score", "desc") == [
        rows[i] for i in (4, 1, 3, 2, 0, 5)]
    assert filtered_evaluation_rows(rows, "", "000002", "", "asc") == [rows[2]]
    assert filtered_evaluation_rows(rows, "", "", "", "asc") == rows
    with pytest.raises(ValueError):
        filtered_evaluation_rows(rows, "unknown", "", "", "asc")
