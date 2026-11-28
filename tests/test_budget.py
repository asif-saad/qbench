"""Budget guard: estimates, ledger, no-rerun check, refusal reasons."""

import json
import sys
from pathlib import Path

import pytest

from qbench.budget import (Estimate, check, estimate_job, ledger_seconds, period_start,
                           session_already_run)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from pilot import fit  # noqa: E402

IQM = {"credits_per_second": 0.5}


def test_estimate_unknown_until_pilot():
    dev = {"backend": "garnet", "qpu_estimate": {"per_job_s": None, "per_shot_s": None}}
    assert estimate_job(dev, IQM, 12, 1000).seconds is None
    assert check(estimate_job(dev, IQM, 12, 1000), 600, 30)  # refused


def test_estimate_and_credits():
    dev = {"backend": "garnet", "qpu_estimate": {"per_job_s": 2.0, "per_shot_s": 0.001}}
    e = estimate_job(dev, IQM, 2, 1000)
    assert e.seconds == pytest.approx(4.0) and e.credits == pytest.approx(2.0)
    assert check(e, None, 30) == []
    assert check(e, None, 2.0)  # 2.0 * 1.2 margin > 2.0 left
    assert check(Estimate("fez", 10, None), 11, None)  # 12 s with margin > 11 s


def test_ledger_and_rerun(tmp_path):
    (tmp_path / "pilot").mkdir()
    recs = {"S1__iqm_garnet__a.json": {"provider": "iqm", "is_mock": False, "qpu_seconds": 3.0,
                                       "submit_time_utc": "2026-11-02T10:00:00+00:00"},
            "pilot/P__iqm_garnet__b.json": {"provider": "iqm", "is_mock": False, "qpu_seconds": 1.5,
                                            "submit_time_utc": "2026-10-31T10:00:00+00:00"},
            "M1__mock_garnet__c.json": {"provider": "iqm", "is_mock": True, "qpu_seconds": 99}}
    for name, rec in recs.items():
        (tmp_path / name).write_text(json.dumps(rec))
    assert ledger_seconds(tmp_path, "iqm") == pytest.approx(4.5)
    assert ledger_seconds(tmp_path, "iqm", since_utc="2026-11-01") == pytest.approx(3.0)
    assert session_already_run(tmp_path, "S1", "iqm_garnet")
    assert not session_already_run(tmp_path, "S2", "iqm_garnet")


def test_pilot_fit():
    f = fit([(16384, 10.0), (4096, 4.0)])
    assert f["per_shot_s"] == pytest.approx(6 / 12288)
    assert f["per_job_s"] == pytest.approx(4.0 - 4096 * 6 / 12288)


def test_usage_amendments_override(tmp_path):
    from qbench.budget import append_amendment, effective_qpu_seconds, usage_amendments

    rec = {"job_id": "j1", "provider": "ibm", "is_mock": False, "qpu_seconds": 0}
    (tmp_path / "S__ibm_x__j1.json").write_text(json.dumps(rec))
    assert ledger_seconds(tmp_path, "ibm") == 0
    append_amendment(tmp_path, "j1", 3, "test")
    assert effective_qpu_seconds(rec, usage_amendments(tmp_path)) == 3
    assert ledger_seconds(tmp_path, "ibm") == 3
    assert json.loads((tmp_path / "S__ibm_x__j1.json").read_text())["qpu_seconds"] == 0  # raw untouched


def test_iqm_ceil_billing(tmp_path):
    dev = {"backend": "garnet", "qpu_estimate": {"per_job_s": 0.26, "per_shot_s": 0.0003}}
    e = estimate_job(dev, {"credits_per_second": 0.5, "ceil_seconds_per_job": True}, 2, 2000)
    assert e.seconds == pytest.approx(1.46) and e.credits == pytest.approx(1.0)  # ceil -> 2 s
    for jid, sec in (("a", 0.556021), ("b", 1.446771)):  # the 2026-10-31 Garnet pilot
        (tmp_path / f"P__iqm_garnet__{jid}.json").write_text(json.dumps(
            {"job_id": jid, "provider": "iqm", "is_mock": False, "qpu_seconds": sec}))
    assert ledger_seconds(tmp_path, "iqm", ceil_per_job=True) * 0.5 == 1.5  # dashboard: -1.50


def test_period_start_calendar_month():
    from datetime import datetime, timezone
    now = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
    assert period_start({"budget_period": "calendar_month"}, now) == "2026-12-01"
    assert period_start({"budget_period_start": "2026-11-01"}, now) == "2026-11-01"
    assert period_start({}, now) is None
