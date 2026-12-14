"""Read one pinned source tree with its own selectors, without importing test modules."""

import csv
import json
import os
import runpy
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.getcwd())
from tests.ci import ci_policy, ci_register, file_run, run_suite, stage_selection

# Ruby's bundled Psych reads the YAML in one process; YAML 1.1 parses an unquoted "on" as true.
YAML_READER = """
out = {}
ARGV.each do |path|
  wf = YAML.safe_load(File.read(path))
  wf["on"] = wf.delete(true) if wf.key?(true)
  out[File.basename(path)] = wf
end
puts JSON.generate(out)
"""


def workflows():
    paths = sorted(Path(".github/workflows").glob("*.y*ml"))
    raw = subprocess.check_output(["ruby", "-ryaml", "-rjson", "-e", YAML_READER, *paths])
    return json.loads(raw)


def entry_state(repo, name):
    with (HERE / "actions-state.tsv").open() as fp:
        for row in csv.DictReader(fp, delimiter="\t"):
            if (row["repository"], row["workflow_path"]) == (repo, ".github/workflows/" + name):
                return row["state"]
    return "unlisted"


def weekday_cron(day, entries):
    for entry in entries:
        expr = entry["cron"]
        minute, hour, dom, month, weekdays = expr.split()
        assert (minute, hour, dom, month) == ("0", "15", "*", "*"), expr
        for part in weekdays.split(","):
            ends = [int(x) for x in part.split("-")]
            if ends[0] <= day <= ends[-1]:
                return expr
    raise ValueError(f"no scheduled event for weekday {day}")


def suites_for(wf):
    result = set(wf["jobs"])
    for job in wf["jobs"].values():
        if job.get("uses", "").endswith("_run-ci-b200.yml"):
            for key, expr in job["with"].items():
                if key.startswith("run_"):
                    result.update(s for s in run_suite.CI_SUITES[ci_register.HWBackend.CUDA] if s in expr)
    return result


def file_example(scenario, regs, repo, wfs):
    handler = runpy.run_path(".github/workflows/scripts/comment_ci_command.py")
    evidence = {"handler_repository": handler["REPOSITORY"]}
    try:
        command = handler["parse_command"](scenario["command"])
        evidence["parser"] = command._asdict()
        plan = file_run.plan_file_run(regs, command.test_file, "dev", hw=getattr(command, "hw", "auto"))
    except (handler["CommentCommandError"], file_run.FileRunError) as exc:
        evidence["error"] = str(exc)
        return {}, {}, evidence
    evidence["resolver"] = plan
    key = command.test_file + "|" + plan["hw"].upper()
    scope = {key: plan["suite"]}
    if handler["REPOSITORY"] != repo:
        evidence["gate"] = "comment handler points at " + handler["REPOSITORY"]
        return scope, {}, evidence
    evidence["gate"] = "authorized comment, successful upstream dependencies assumed"
    assert any(
        "outputs.hw" in str(j.get("if", "")) and "'" + plan["hw"] + "'" in str(j["if"])
        for j in wfs["run-ci-file.yml"]["jobs"].values()
    ), plan
    return scope, scope.copy(), evidence


def stage_example(s, regs, repo, wfs, changed_file):
    event = s["event"]
    labels = s.get("labels", [])
    pr = wfs["pr-test.yml"]
    schedule = weekday_cron(s["utc_weekday"], pr["on"]["schedule"]) if event == "schedule" else ""
    wf_policy = ci_policy.resolve_workflow_inputs(event, schedule, json.dumps(labels), s.get("cadence", ""))
    raw_labels = set(wf_policy.raw_labels)
    policy = ci_policy.resolve_policy(wf_policy.cadence, raw_labels)
    skipped = set(wf_policy.skipped_stages)
    changed = None
    if event == "pull_request":
        if s["changed"] is not None:
            changed_file.write_bytes(b"".join(word.encode() + b"\0" for row in s["changed"] for word in row))
            changed = stage_selection.read_changed_files(str(changed_file))
        skipped.update(
            stage_selection.select_skipped_gpu_stages(
                event_name=event,
                changed_files=changed,
                registrations=regs,
                run_policy=policy,
                raw_labels=raw_labels,
            )
        )

    gates = {}
    if event == "pull_request" and s["base"] != "main" and not any(label.startswith("run-ci") for label in labels):
        assert "default_branch" in pr["jobs"]["resolve-ci-policy"]["if"]
        gates["CPU"] = gates["CUDA"] = "non-default base without run-ci label"
    if s.get("entry") == "release-branch-cut.yml":
        gate = wfs[s["entry"]]["jobs"]["cut-release-branch"]["if"]
        if repo not in gate:
            gates["CPU"] = gates["CUDA"] = gate
    amd_entry = wfs["pr-test-rocm.yml"]
    if event == "pull_request":
        for wf, backends in ((pr, ("CPU", "CUDA")), (amd_entry, ("ROCM",))):
            if s["action"] not in wf["on"][event]["types"]:
                gates.update(dict.fromkeys(backends, "pull_request.types does not subscribe to " + s["action"]))
            elif s["action"] == "closed":
                assert "closed" in wf["jobs"]["resolve-ci-policy"]["if"]
                gates.update(dict.fromkeys(backends, "closed event stops at resolve-ci-policy"))
    if entry_state(repo, "pr-test-rocm.yml") == "disabled_manually":
        gates["ROCM"] = "pr-test-rocm.yml disabled_manually"
    elif event not in amd_entry["on"] or s.get("entry"):
        gates["ROCM"] = "no local ROCm entry for this event/caller"

    evidence = {
        "cron": schedule,
        "cadence": policy.cadence,
        "labels": sorted(raw_labels),
        "skipped_stages": sorted(skipped),
        "entry_gates": gates,
        "write_baseline": policy.write_baseline,
    }
    scope, routed = {}, defaultdict(set)
    for reg in regs:
        if not reg.disabled and ci_policy.registration_matches_selection(
            reg.labels,
            reg.nightly,
            admit_nightly_tests=policy.admit_nightly_tests,
            include_labels=policy.include_labels,
        ):
            scope[reg.filename + "|" + reg.backend.name] = reg.suite
    for hw, suites in run_suite.CI_SUITES.items():
        if hw.name in gates:
            continue
        present = suites_for(amd_entry if hw.name == "ROCM" else pr)
        for suite in sorted((set(suites) & present) - skipped):
            selected, _ = run_suite.filter_tests(
                regs,
                hw,
                suite,
                policy.admit_nightly_tests,
                set(policy.include_labels),
                policy.dispatch_arches,
                policy.absorb,
            )
            if hasattr(run_suite, "cluster_backend_groups"):
                groups = run_suite.cluster_backend_groups(selected, hw, suite, policy.cluster_backends)
            else:
                groups = {("ray" if hw.name == "CUDA" else None): selected}
            for backend, group in groups.items():
                for test in group:
                    routed[test.filename + "|" + hw.name].add(suite + ("@" + backend if backend else ""))
    if changed and "ROCM" not in gates and "rocm_file_jobs" in amd_entry["jobs"]["resolve-ci-policy"]["outputs"]:
        from tests.ci import rocm_file_plan

        if rocm_file_plan.is_opted_in(raw_labels):
            jobs, warnings = rocm_file_plan.plan_jobs(changed, regs, policy, raw_labels, skipped)
            evidence["rocm_file_warnings"] = warnings
            for job in jobs:
                routed[job["test_file"] + "|ROCM"].add(job["suite"] + "@changed-file")
    return scope, {k: ",".join(sorted(v)) for k, v in routed.items()}, evidence


def main():
    repo = sys.argv[1]
    wfs = workflows()
    files = ci_register.discover_ci_files()
    regs = ci_register.collect_tests(files)
    results, by_key = {}, {}
    for reg in regs:
        key = reg.filename + "|" + reg.backend.name
        assert key not in by_key, key
        by_key[key] = dict(asdict(reg), backend=reg.backend.name)
    with tempfile.TemporaryDirectory() as tmp:
        for scenario in json.loads((HERE / "scenarios.json").read_text()):
            if scenario["event"] == "issue_comment":
                scope, routed, evidence = file_example(scenario, regs, repo, wfs)
            else:
                scope, routed, evidence = stage_example(scenario, regs, repo, wfs, Path(tmp) / "diff")
            results[scenario["id"]] = dict(candidates=scope, routed=routed, evidence=evidence)
    print(
        json.dumps(
            dict(registrations=by_key, files=sorted(files), scenarios=results, workflows=wfs),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
