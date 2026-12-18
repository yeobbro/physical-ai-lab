"""The report and the README may only state success rates that a recorded run backs up."""
from pathlib import Path

import pytest

from minivla.runs import unrecorded_claims

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["docs/REPORT.md", "README.md"])
def test_every_success_rate_in_the_document_is_a_recorded_result(name):
    assert unrecorded_claims((REPO / name).read_text(), REPO / "runs") == []


def test_report_shows_every_final_result():
    text = (REPO / "docs/REPORT.md").read_text()
    for count in ["84/100", "10/100", "88/100", "68/100", "44/100", "37/100", "51/100", "41/100", "67/100"]:
        assert count in text
