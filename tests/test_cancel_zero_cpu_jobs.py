import re
import time
import pandas as pd
import pytest
from src.job_defense_shield.alert.cancel_zero_cpu_jobs import CancelZeroCpuJobs


def make_jobs(rows):
    """Build the sacct-like dataframe from (jobid, user, cores, gpus, minutes)."""
    df = pd.DataFrame(rows, columns=["jobid", "user", "cores", "gpus", "minutes"])
    df["jobidraw"] = df["jobid"]
    df["elapsedraw"] = df["minutes"] * 60 + 30
    df["cluster"] = "bouchet"
    df["partition"] = "day"
    df["state"] = "RUNNING"
    df["qos"] = "normal"
    df["jobname"] = "myjob"
    df["limit-minutes"] = 1440
    return df.drop(columns=["minutes"])


def fake_prometheus(since_start, by_window):
    """Return a replacement for query_prometheus. since_start maps jobid to
       CPU-seconds since the job started; by_window maps a window in seconds
       to a dictionary of jobid to CPU-seconds in that window."""
    def query_prometheus(self, query):
        match = re.search(r"\[(\d+)s\]", query)
        values = by_window[int(match.group(1))] if match else since_start
        result = [{"metric": {"jobid": j}, "value": [0, str(v)]} for j, v in values.items()]
        return {"status": "success", "data": {"result": result}}
    return query_prometheus


def make_params(tmp_path, **extra):
    params = {"cluster": "bouchet",
              "partitions": ["day"],
              "sampling_period_minutes": 15,
              "email_files_path": "email",
              "jobid_cache_path": str(tmp_path),
              "no_emails_to_users": False,
              "verbose": False,
              "ldap": {}}
    params.update(extra)
    return params


FIXED = {"first_warning_minutes": 60,
         "cancel_minutes": 120,
         "email_file_first_warning": "cancel_cpu_jobs_warning_1.txt",
         "email_file_cancel": "cancel_cpu_jobs_scancel_3.txt"}

SLIDING = {"sliding_warning_minutes": 120,
           "sliding_cancel_minutes": 240,
           "email_file_sliding_warning": "cancel_cpu_jobs_sliding_warning.txt",
           "email_file_sliding_cancel": "cancel_cpu_jobs_sliding_cancel.txt"}


def test_fixed_window(tmp_path, monkeypatch):
    df = make_jobs([("1", "alice", 4, 0, 120),    # idle, at cancel time
                    ("2", "bob",   4, 0, 120),    # busy, at cancel time
                    ("3", "carol", 4, 0, 60),     # idle, at first warning
                    ("4", "dave",  4, 1, 120),    # idle but has a GPU
                    ("5", "erin",  1, 0, 120),    # idle but only 1 core
                    ("6", "frank", 4, 0, 90),     # idle but between bands
                    ("7", "grace", 4, 0, 120)])   # no data in Prometheus
    seconds = 4 * 120 * 60
    since_start = {"1": 0.01 * seconds,  # 1% -> idle with util_thres 1.0
                   "2": 0.5 * seconds,
                   "3": 1.0,
                   "4": 0.0,
                   "5": 0.0,
                   "6": 0.0}
    monkeypatch.setattr(CancelZeroCpuJobs, "query_prometheus",
                        fake_prometheus(since_start, {}))
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path),
                              **make_params(tmp_path, **FIXED))
    assert sorted(alert.df.jobid) == ["1", "3"]
    alert.create_emails("basic")
    assert alert.cancellations == ["1"]
    users = [(user, usr is None) for user, _, usr in alert.emails]
    assert sorted(users) == [("alice", False), ("carol", True)]


def test_sliding_window_warns_then_cancels(tmp_path, monkeypatch):
    df = make_jobs([("1", "alice", 8, 0, 300),
                    ("2", "bob",   8, 0, 300)])
    by_window = {7200: {"1": 0.0, "2": 0.0},
                 14400: {"1": 0.0, "2": 8 * 3600.0}}
    monkeypatch.setattr(CancelZeroCpuJobs, "query_prometheus",
                        fake_prometheus({}, by_window))
    params = make_params(tmp_path, **SLIDING)

    # first run: both jobs are idle over the warning window, so both are warned
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path), **params)
    assert alert.sliding_warnings == ["1", "2"]
    assert alert.sliding_cancellations == []

    # move the warnings back in time so that the cancellation check is due
    cache_file = tmp_path / ".sliding_cpu_cache_bouchet_day.csv"
    cache = pd.read_csv(cache_file, dtype={"jobid": str})
    cache["warned_time"] -= 7200
    cache.to_csv(cache_file, index=False)

    # second run: job 1 stayed idle and is cancelled; job 2 used the CPUs
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path), **params)
    assert alert.sliding_cancellations == ["1"]
    assert alert.sliding_warnings == []
    assert pd.read_csv(cache_file).empty
    alert.create_emails("basic")
    assert [(user, usr is None) for user, _, usr in alert.emails] == [("alice", False)]


def test_sliding_window_keeps_recent_warning(tmp_path, monkeypatch):
    df = make_jobs([("1", "alice", 8, 0, 300)])
    pd.DataFrame({"jobid": ["1"], "warned_time": [round(time.time()) - 600]}).to_csv(
        tmp_path / ".sliding_cpu_cache_bouchet_day.csv", index=False)
    by_window = {7200: {"1": 0.0}, 14400: {"1": 0.0}}
    monkeypatch.setattr(CancelZeroCpuJobs, "query_prometheus",
                        fake_prometheus({}, by_window))
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path),
                              **make_params(tmp_path, **SLIDING))
    # warned 10 minutes ago: neither a new warning nor a cancellation yet
    assert alert.sliding_warnings == []
    assert alert.sliding_cancellations == []
    cache = pd.read_csv(tmp_path / ".sliding_cpu_cache_bouchet_day.csv", dtype={"jobid": str})
    assert cache.jobid.tolist() == ["1"]


def test_failed_query_cancels_nothing(tmp_path, monkeypatch):
    df = make_jobs([("1", "alice", 4, 0, 120)])
    def broken(self, query):
        raise ConnectionError("prometheus is down")
    monkeypatch.setattr(CancelZeroCpuJobs, "query_prometheus", broken)
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path),
                              **make_params(tmp_path, **FIXED))
    assert alert.df.empty


@pytest.mark.parametrize("do_not_cancel", [True, False])
def test_do_not_cancel(tmp_path, monkeypatch, do_not_cancel):
    df = make_jobs([("1", "alice", 4, 0, 120)])
    monkeypatch.setattr(CancelZeroCpuJobs, "query_prometheus",
                        fake_prometheus({"1": 0.0}, {}))
    calls = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **kwargs: calls.append(cmd))
    alert = CancelZeroCpuJobs(df, 1, "cancel_zero_cpu_jobs", str(tmp_path),
                              **make_params(tmp_path, do_not_cancel=do_not_cancel, **FIXED))
    alert.create_emails("basic")
    alert.cancel_jobs()
    # a dry run never emails users and never calls scancel
    assert alert.no_emails_to_users is do_not_cancel
    assert calls == ([] if do_not_cancel else [["scancel", "1"]])
    assert alert.emails[0][1].startswith("NOTE:") is do_not_cancel
