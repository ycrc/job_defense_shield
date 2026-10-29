import os
import sys
import subprocess
import time
from typing import Optional
import requests
import pandas as pd
from ..base import Alert
from ..utils import SECONDS_PER_MINUTE as spm
from ..utils import SECONDS_PER_HOUR as sph
from ..utils import MINUTES_PER_HOUR as mph
from ..greeting import GreetingFactory
from ..email_translator import EmailTranslator


class CancelZeroCpuJobs(Alert):

    """
    Send warnings and automatically cancel CPU jobs whose allocated CPU-cores
    are idle. This is the CPU counterpart of CancelZeroGpuJobs and has the same
    two approaches: a fixed window over the first N minutes of the job and a
    sliding window over the last N minutes of the job. When both are used,
    the sliding window only considers jobs that have run for longer than
    cancel_minutes plus sampling_period_minutes, so the two never overlap.

    A job is idle when the CPU-time that it used is less than or equal to
    util_thres percent of its allocated CPU-time (cores x seconds). A running
    job never uses exactly zero CPU-time, so util_thres is a small percentage
    rather than 0.

    Only jobs without GPUs and with at least min_cores CPU-cores are
    considered. GPU jobs belong to cancel-zero-gpu-jobs, and a 1-core job is
    often a workflow manager (Nextflow, Snakemake) that is idle by design.

    Unlike CancelZeroGpuJobs, the CPU-time of every running job is read with
    one bulk Prometheus query per window instead of one query per job. The
    fixed window therefore needs no cache, and the sliding window only caches
    the time at which each job was warned.

    Setting do_not_cancel to True is a dry run: no job is cancelled and no
    email goes to users. The emails go to admin_emails only, with a note at
    the top. This differs from CancelZeroGpuJobs, where do_not_cancel still
    tells users that their jobs were cancelled.

    The cgroup exporter labels each job with its raw job ID. Slurm 26 and
    later can label jobs with a SLUID instead (see jobstats.py); such jobs
    would get no data here and would never be counted as idle.
    """

    def __init__(self, df, days_between_emails, violation, vpath, **kwargs):
        super().__init__(df, days_between_emails, violation, vpath, **kwargs)

    def _add_required_fields(self):
        if not hasattr(self, "email_subject"):
            self.email_subject = "Jobs with Idle CPU-Cores"
        if not hasattr(self, "util_thres"):
            self.util_thres = 1.0  # percent of the allocated CPU-time
        if not hasattr(self, "min_cores"):
            self.min_cores = 2
        if not hasattr(self, "do_not_cancel"):
            self.do_not_cancel = False
        if not hasattr(self, "unlimited"):
            self.unlimited = True
        if self.do_not_cancel:
            # dry run: only the admins see the emails
            self.no_emails_to_users = True
        self.cancellations = []
        self.sliding_warnings = []
        self.sliding_cancellations = []

    ##########################
    ## PROMETHEUS FUNCTIONS ##
    ##########################
    def query_prometheus(self, query: str) -> dict:
        """Run an instant query against the Prometheus server that jobstats
           uses and return the JSON response."""
        sys.path.append(self.jobstats_config_path)
        from config import PROM_SERVER
        params = {"query": query, "time": round(time.time())}
        response = requests.get(f"{PROM_SERVER}/api/v1/query", params, timeout=120)
        return response.json()

    def cpu_seconds_by_jobid(self, window_seconds: Optional[int]=None) -> dict:
        """Return a dictionary of raw job ID to CPU-seconds for every running
           job on the cluster. If window_seconds is None then the value is the
           CPU-seconds used since the job started. Otherwise it is the
           CPU-seconds used during the last window_seconds. The labels match
           the query that jobstats uses for total_time."""
        selector = (f'cgroup_cpu_total_seconds{{cluster="{self.cluster}",'
                    'step="",task=""}')
        if window_seconds is None:
            query = f"sum by (jobid) ({selector})"
        else:
            query = f"sum by (jobid) (increase({selector}[{window_seconds}s]))"
        try:
            response = self.query_prometheus(query)
            results = response["data"]["result"]
            return {r["metric"]["jobid"]: float(r["value"][1]) for r in results}
        except Exception as e:
            # With no data, no job counts as idle, so nothing gets cancelled.
            print(f"ERROR: Prometheus query failed ({e}): {query}")
            return {}

    def cpu_util_pct(self, df: pd.DataFrame, window_seconds: Optional[int]=None) -> pd.Series:
        """Return the percent of the allocated CPU-time that each job used.
           Jobs with no data in Prometheus get NaN, which never compares as
           less than or equal to util_thres, so they are never idle."""
        used = self.cpu_seconds_by_jobid(window_seconds)
        seconds = df.elapsedraw if window_seconds is None else window_seconds
        util = 100 * df.jobidraw.astype(str).map(used) / (df.cores * seconds)
        num_missing = int(util.isna().sum())
        if num_missing:
            print(f"INFO: No CPU data in Prometheus for {num_missing} of {len(df)} "
                  "jobs. These jobs are treated as not idle.")
        return util

    def running_cpu_jobs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the running jobs that this alert applies to."""
        df = df[(df.state == "RUNNING") &
                (df.gpus == 0) &
                (df.cores >= self.min_cores) &
                (df.cluster == self.cluster) &
                (~df.qos.isin(self.excluded_qos)) &
                (~df.partition.isin(self.excluded_partitions)) &
                (~df.user.isin(self.excluded_users))].copy()
        if "*" not in self.partitions:
            df = df[df.partition.isin(self.partitions)]
        df["jobid"] = df["jobid"].astype(str)
        return df

    def _filter_and_add_new_fields(self):
        clus_part = f"{self.cluster} ({super().partitions_str()})"
        if self.do_not_cancel:
            mode = "dry run: do_not_cancel is True, so no job is cancelled"
        else:
            mode = "jobs WILL be cancelled when run with --email"
        print(f"INFO: Idle CPU-cores alert on {clus_part} ({mode}).")
        self.lg = self.df.copy()
        self.df = pd.DataFrame()
        ###########################################
        ## FIXED WINDOW OVER THE FIRST N MINUTES ##
        ###########################################
        if hasattr(self, "cancel_minutes"):
            jobs = self.running_cpu_jobs(self.lg)
            if not self.unlimited:
                jobs = jobs[jobs["limit-minutes"] >= self.cancel_minutes]
            # keep jobs whose elapsed time falls in a warning or cancel band
            # that is one sampling period wide, so each email is sent once
            bands = [getattr(self, name) for name in ["first_warning_minutes",
                                                      "second_warning_minutes",
                                                      "cancel_minutes"]
                     if hasattr(self, name)]
            in_band = pd.Series(False, index=jobs.index)
            for minutes in bands:
                lower = minutes * spm
                upper = lower + self.sampling_period_minutes * spm
                in_band |= (jobs.elapsedraw >= lower) & (jobs.elapsedraw < upper)
            jobs = jobs[in_band]
            if not jobs.empty:
                print(f"INFO: Fixed Window: Checking {len(jobs)} running CPU jobs.")
                jobs["util"] = self.cpu_util_pct(jobs)
                jobs = jobs[jobs["util"] <= self.util_thres]
                print(f"INFO: Fixed Window: {len(jobs)} jobs with idle CPU-cores.")
            self.df = jobs

        ############################################
        ## SLIDING WINDOW OVER THE LAST N MINUTES ##
        ############################################
        if hasattr(self, "sliding_warning_minutes") and \
           hasattr(self, "sliding_cancel_minutes"):
            if hasattr(self, "cancel_minutes"):
                lower = max(self.cancel_minutes + self.sampling_period_minutes,
                            self.sliding_warning_minutes) * spm
            else:
                lower = self.sliding_warning_minutes * spm
            jobs = self.running_cpu_jobs(self.lg)
            jobs = jobs[jobs.elapsedraw >= lower]
            if not hasattr(self, "jobid_cache_path") or \
               not os.path.isdir(self.jobid_cache_path):
                print("ERROR: 'jobid_cache_path' must exist to use sliding_cancel_minutes.")
                jobs = jobs.iloc[0:0]
            else:
                self.sliding_window(jobs)
            self.lg = jobs
        else:
            self.lg = pd.DataFrame()

    def sliding_window(self, jobs: pd.DataFrame) -> None:
        """Warn about jobs that were idle for the last sliding_warning_minutes.
           Cancel a warned job if, sliding_cancel_minutes - sliding_warning_minutes
           after the warning, it was idle for the last sliding_cancel_minutes.

           The cache file holds the jobid and warning time of each warned job.
           A warned job that used the CPUs again is removed from the cache, so
           it gets a new warning before it can be cancelled. Jobs that are no
           longer running drop out of the cache."""
        prts = super().partitions_str(join_char="_", underscores=True)
        cache_file = os.path.join(self.jobid_cache_path,
                                  f".sliding_cpu_cache_{self.cluster}_{prts}.csv")
        if os.path.isfile(cache_file):
            cache = pd.read_csv(cache_file, dtype={"jobid": str, "warned_time": "int64"})
            warned = dict(zip(cache.jobid, cache.warned_time))
        else:
            warned = {}
        self.window_util = {}
        if not jobs.empty:
            warning_seconds = self.sliding_warning_minutes * spm
            cancel_seconds = self.sliding_cancel_minutes * spm
            now = round(time.time())
            msg = f"INFO: Sliding Window: Checking {len(jobs)} running CPU jobs."
            print(msg, flush=True)
            # jobs that were warned long enough ago to be checked for cancellation
            due = [j for j in jobs.jobid
                   if j in warned and now - warned[j] >= cancel_seconds - warning_seconds]
            util_warn = dict(zip(jobs.jobid, self.cpu_util_pct(jobs, warning_seconds)))
            util_cancel = {}
            if due:
                due_jobs = jobs[jobs.jobid.isin(due)]
                util_cancel = dict(zip(due_jobs.jobid,
                                       self.cpu_util_pct(due_jobs, cancel_seconds)))
            new_cache = []
            for jobid in jobs.jobid:
                if jobid in due:
                    # the job is cancelled or forgotten, so it leaves the cache
                    if util_cancel[jobid] <= self.util_thres:
                        self.sliding_cancellations.append(jobid)
                        self.window_util[jobid] = util_cancel[jobid]
                elif jobid in warned:
                    new_cache.append([jobid, warned[jobid]])
                elif util_warn[jobid] <= self.util_thres:
                    self.sliding_warnings.append(jobid)
                    self.window_util[jobid] = util_warn[jobid]
                    new_cache.append([jobid, now])
            msg = (f"INFO: Sliding Window: {len(self.sliding_warnings)} jobs to warn, "
                   f"{len(self.sliding_cancellations)} jobs to cancel.")
            print(msg)
        else:
            new_cache = []
        out = pd.DataFrame(new_cache, columns=["jobid", "warned_time"])
        out.to_csv(cache_file, index=False)

    ############
    ## EMAILS ##
    ############
    def _table(self, jobs: pd.DataFrame, util: pd.Series, state: str="") -> pd.DataFrame:
        """Return the table of jobs that goes into the emails."""
        tbl = pd.DataFrame({"JobID": jobs.jobid,
                            "Cluster": jobs.cluster,
                            "Partition": jobs.partition})
        if state:
            tbl["State"] = state
        tbl["Cores"] = jobs.cores
        tbl["CPU-Util"] = util.apply(lambda x: f"{x:.1f}%")
        tbl["Hours"] = jobs.elapsedraw.apply(lambda x: round(x / sph, 1))
        return tbl

    def _render(self, email_file: str, tags: dict) -> str:
        """Fill in the email template. In a dry run, add a note at the top."""
        email = EmailTranslator(self.email_files_path, email_file, tags).replace_tags()
        if self.do_not_cancel:
            note = ("NOTE: do_not_cancel is True. No job was cancelled and "
                    "this email was not sent to the user.\n\n")
            email = note + email
        return email

    def _violation_rows(self, user: str, tbl: pd.DataFrame) -> pd.DataFrame:
        """Return the rows written to the violation log of the user."""
        usr = tbl.copy()
        usr["User"] = user
        if "*" in self.partitions:
            usr["Alert-Partitions"] = "ALL-PARTITIONS"
        else:
            usr["Alert-Partitions"] = ",".join(sorted(set(self.partitions)))
        return usr[["User",
                    "Cluster",
                    "Alert-Partitions",
                    "JobID",
                    "Partition",
                    "Cores",
                    "CPU-Util",
                    "Hours"]]

    def _common_tags(self, greeting, user: str, tbl: pd.DataFrame) -> dict:
        indent = 4 * " "
        table = tbl.drop(columns=["Cluster"]).to_string(index=False, justify="center")
        jobid = tbl.JobID.values[0]
        return {"<GREETING>": greeting.greeting(user),
                "<CLUSTER>": self.cluster,
                "<PARTITIONS>": ",".join(sorted(set(tbl.Partition))),
                "<SAMPLING>": str(self.sampling_period_minutes),
                "<UTIL-THRES>": str(self.util_thres),
                "<TABLE>": "\n".join([indent + row for row in table.split("\n")]),
                "<JOBSTATS>": f"{indent}$ jobstats {jobid}",
                "<SCANCEL>": f"{indent}$ scancel {jobid}"}

    def create_emails(self, method):
        """Emails are sent immediately, without regard to the violation history
           of the user, since this alert is urgent."""
        g = GreetingFactory(self.ldap).create_greeting(method)
        self.cancellations = []
        ##################
        ## FIXED WINDOW ##
        ##################
        if hasattr(self, "cancel_minutes") and not self.df.empty:
            period = self.sampling_period_minutes * spm
            # (email file attribute, lower bound in minutes, is cancellation)
            stages = []
            if hasattr(self, "first_warning_minutes"):
                stages.append(("email_file_first_warning", self.first_warning_minutes, False))
            if hasattr(self, "first_warning_minutes") and \
               hasattr(self, "second_warning_minutes"):
                stages.append(("email_file_second_warning", self.second_warning_minutes, False))
            stages.append(("email_file_cancel", self.cancel_minutes, True))
            for user in self.df.user.unique():
                for email_file_attr, minutes, is_cancel in stages:
                    lower = minutes * spm
                    msk = (self.df.user == user) & (self.df.elapsedraw >= lower)
                    if not is_cancel:
                        msk &= self.df.elapsedraw < lower + period
                    usr = self.df[msk]
                    if usr.empty:
                        continue
                    tbl = self._table(usr, usr["util"], "CANCELLED" if is_cancel else "")
                    tags = self._common_tags(g, user, tbl)
                    tags["<MINUTES-1ST>"] = str(getattr(self, "first_warning_minutes", ""))
                    tags["<HOURS-1ST>"] = f"{round(getattr(self, 'first_warning_minutes', 0) / mph)}"
                    tags["<MINUTES-2ND>"] = str(getattr(self, "second_warning_minutes", ""))
                    tags["<CANCEL-MIN>"] = str(self.cancel_minutes)
                    tags["<CANCEL-HRS>"] = f"{round(self.cancel_minutes / mph)}"
                    email = self._render(getattr(self, email_file_attr), tags)
                    if is_cancel:
                        self.emails.append((user, email, self._violation_rows(user, tbl)))
                        self.cancellations.extend(tbl.JobID.tolist())
                    else:
                        self.emails.append((user, email, None))

        ####################
        ## SLIDING WINDOW ##
        ####################
        if hasattr(self, "sliding_warning_minutes") and \
           hasattr(self, "sliding_cancel_minutes") and \
           not self.lg.empty:
            stages = [("email_file_sliding_warning", self.sliding_warnings, False),
                      ("email_file_sliding_cancel", self.sliding_cancellations, True)]
            for email_file_attr, jobids, is_cancel in stages:
                jobs = self.lg[self.lg.jobid.isin(jobids)]
                for user in jobs.user.unique():
                    usr = jobs[jobs.user == user]
                    util = usr.jobid.map(self.window_util)
                    tbl = self._table(usr, util, "CANCELLED" if is_cancel else "")
                    tags = self._common_tags(g, user, tbl)
                    tags["<WARNING-MIN>"] = str(self.sliding_warning_minutes)
                    tags["<WARNING-HRS>"] = f"{round(self.sliding_warning_minutes / mph)}"
                    tags["<CANCEL-MIN>"] = str(self.sliding_cancel_minutes)
                    tags["<CANCEL-HRS>"] = f"{round(self.sliding_cancel_minutes / mph)}"
                    email = self._render(getattr(self, email_file_attr), tags)
                    if is_cancel:
                        self.emails.append((user, email, self._violation_rows(user, tbl)))
                    else:
                        self.emails.append((user, email, None))

    def cancel_jobs(self) -> None:
        """Call scancel on each jobid. For this to work, the code must be run by
           a user with sufficient privileges. A job that ended in the meantime
           makes scancel fail, which must not stop the other cancellations."""
        jobids = self.cancellations + self.sliding_cancellations
        if self.do_not_cancel:
            for jobid in jobids:
                print(f"INFO: Would cancel job {jobid} on {self.cluster} (do_not_cancel is True).")
            return
        for jobid in jobids:
            try:
                subprocess.run(["scancel", str(jobid)],
                               stdout=subprocess.PIPE,
                               timeout=10,
                               text=True,
                               check=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"WARNING: scancel {jobid} failed ({e}).")
                continue
            print(f"INFO: Cancelled job {jobid} on {self.cluster} due to idle CPU-cores.")

    def generate_report_for_admins(self, keep_index: bool=False) -> str:
        """The emails are the report for this alert."""
        return ""
