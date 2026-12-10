"""Organizer-owned gate for the polymul WORK claim.

Reads the submission's declared WORK, toolchain and harness revision from stdin.
It passes only when WORK is a whole number in the allowed range and the declared
toolchain and harness are the pinned ones, and then reports that WORK.

It never sees the submitted files and never runs the meter. A pass binds the
score to the declared number. It does not establish that the number was measured.
"""
import json
import sys

PINNED_TOOLCHAIN = "1.100.1"
PINNED_HARNESS = "polymul-yukon-dev-v1"
MIN_WORK, MAX_WORK = 1, 400_000_000

inputs = json.load(sys.stdin)
work = inputs["work"]
problems = []
if not (isinstance(work, int) and not isinstance(work, bool) and MIN_WORK <= work <= MAX_WORK):
    problems.append("work out of range")
if inputs["toolchain"] != PINNED_TOOLCHAIN:
    problems.append("toolchain is not 1.100.1")
if inputs["harness"] != PINNED_HARNESS:
    problems.append("harness is not polymul-yukon-dev-v1")
passed = not problems
print(json.dumps({"passed": passed, "work": work if passed else MAX_WORK,
                  "message": "declared WORK accepted for review" if passed else "; ".join(problems)}))
