"""Binary decision from the pytest exit status and the CTRF report of pytest-json-ctrf.

Prints the reward (1 or 0) and exits 0 only when the report is a complete and consistent record
of the five requirement checks. Anything doubtful exits 2 with no decision: an exit status that
is not a check outcome, an unreadable report, a missing, extra or repeated check, a check that
did not finish as passed or failed, or summary counts that contradict the per-check results or
the exit status.

Usage: python3 decide.py <pytest exit status> <ctrf.json>
"""
import collections
import json
import sys

CHECKS = frozenset({
    "test_outputs.py::test_identified_constants",
    "test_outputs.py::test_distillate_profile_prediction",
    "test_outputs.py::test_end_state_and_timing_prediction",
    "test_outputs.py::test_reflux_policy_meets_limits_in_plant",
    "test_outputs.py::test_reflux_policy_batch_time_within_gap",
})


class Undecidable(Exception):
    """The run cannot be turned into a reward."""


def reward_from(status, report):
    if status not in (0, 1):
        raise Undecidable(f"pytest ended with status {status}; only 0 and 1 are check outcomes")
    results = report.get("results") if isinstance(report, dict) else None
    entries = results.get("tests") if isinstance(results, dict) else None
    if not isinstance(entries, list):
        raise Undecidable("the report holds no list of checks")
    names = collections.Counter(e.get("name") for e in entries)
    repeated = sorted(n for n, k in names.items() if k > 1)
    if repeated or set(names) != CHECKS:
        raise Undecidable(f"checks in the report {sorted(names)} are not exactly {sorted(CHECKS)}")
    outcome = collections.Counter(e.get("status") for e in entries)
    unfinished = set(outcome) - {"passed", "failed"}
    if unfinished:
        raise Undecidable(f"checks with status {sorted(unfinished)}")
    summary = results.get("summary")
    want = (("tests", len(entries)), ("passed", outcome["passed"]),
            ("failed", outcome["failed"]), ("skipped", 0), ("pending", 0), ("other", 0))
    if not isinstance(summary, dict) or any(summary.get(k) != v for k, v in want):
        raise Undecidable(f"summary {summary} contradicts the per-check results")
    all_met = outcome["failed"] == 0
    if all_met != (status == 0):
        raise Undecidable(f"status {status} contradicts {outcome['failed']} unmet check(s)")
    return 1 if all_met else 0


def main(argv):
    try:
        status = int(argv[1])
        with open(argv[2], encoding="utf-8") as fh:
            report = json.load(fh)
        reward = reward_from(status, report)
    except (Undecidable, OSError, ValueError, IndexError, AttributeError, TypeError) as exc:
        print(f"no decision: {exc}", file=sys.stderr)
        return 2
    print(reward)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
