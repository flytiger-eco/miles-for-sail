"""Rebuild the static evidence tables from the two source snapshots."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from file_changes import review

HERE = Path(__file__).resolve().parent
REPOS = ("radixark/miles", "flytiger-eco/miles-for-sail")
SHAS = ("4998bbe87cfd6486f2567a9422c4b27b1f3e4708", "9db1e56d3d4940e196e3e1d55c4af273d0623101")
INPUT_DIGESTS = (
    "68f18673520a976a06f3f3099774dcd753546241c95c00e461248f43af3720bd",
    "03da0796865cb2354466352f599e642881bbe35dc60df7b6cec779ebe3a554fc",
)
PRODUCT = {
    "_build-pr-ci-image": "按需构建或复用的 PR 镜像及 tag_available 等输出",
    "_run-ci": "硬件测试结果、运行日志及相应周期的指标",
    "_run-ci-b200": "按文件生成的 B200 资源矩阵和执行结果",
    "_run-ci-b200-batch": "按批执行的逐文件作业结果",
    "_run-ci-k8s": "Kubernetes 集群分片结果",
    "_run-ci-rocm": "AMD 测试分片结果",
    "_run-cpu-ci": "CPU 测试日志与退出状态",
    "approve-trusted-ci": "受信 fork CI 的批准状态",
    "bot-bump-miles-version": "更新版本的提交或 PR",
    "bot-cherry-pick": "发布分支回移结果",
    "bot-slash-lint": "评论触发的格式修复或反馈",
    "build-fork-ci-image": "外部 PR 的镜像与构建反馈",
    "build-wheels": "router、INT4、Transformer Engine、SGLang 的依赖 wheel",
    "cancel-merged-file-ci": "已合入 PR 的单文件运行取消状态",
    "ci-lark-notify": "失败重试、CI 摘要和 Lark 通知",
    "comment-ci-command": "命令鉴权、标签、重跑派发和 PR 反馈",
    "daily-upstream-main": "上游同步结果及可选的同步 PR",
    "docker-build": "开发镜像和关联标签",
    "docker-pr-tag-cleanup": "已关闭 PR 的临时镜像标签清理结果",
    "neon-access": "经授权的 Neon 数据查询或变更结果",
    "ppu-docker-build": "SAIL 配方构建结果，符合发布条件时产生 GHCR 标签",
    "pr-test": "测试选择、镜像解析、CPU 与 CUDA 阶段检查",
    "pr-test-rocm": "ROCm 测试计划、镜像与检查",
    "pr-test-tpu": "TPU launcher 矩阵与作业结果",
    "pre-commit": "pre-commit hooks 检查结果",
    "release-branch-cut": "发布分支、依赖锁和 release-ci 提交状态",
    "release-docker": "正式版 Docker 镜像",
    "release-tag": "经 release-ci 验证的版本标签和发布派发",
    "release-wheel": "正式 Miles wheel 与 sdist 的 release 附件",
    "run-ci-file": "单文件的执行日志和 PR 状态反馈",
    "runner-utilization": "runner 利用率报告",
    "wheel-smoke": "安装验证和可复用的 miles-dist 产物",
}


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tsv(out, name, headers, rows):
    with (out / name).open("w", newline="") as fp:
        writer = csv.writer(fp, delimiter="\t", lineterminator="\n")
        writer.writerow(headers.split())
        writer.writerows(rows)


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def check_source(root, expected):
    digest = hashlib.sha256()
    files = [
        p
        for directory in ("tests", ".github/workflows")
        for p in (root / directory).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != expected:
        raise ValueError(f"Source files under {root} do not match the pinned report. Use a clean commit archive.")


def inventory_workflows(out, roots, sides):
    rows, jobs = [], []
    names = sorted(set(sides[0]["workflows"]) | set(sides[1]["workflows"]))
    for name in names:
        pair = [side["workflows"].get(name) for side in sides]
        shas, triggers = [], []
        for index, (root, wf) in enumerate(zip(roots, pair, strict=True)):
            if wf is None:
                shas.append("")
                triggers.append("")
                continue
            rel = ".github/workflows/" + name
            shas.append(blob((root / rel).read_bytes()))
            triggers.append(", ".join(wf["on"]))
            for jid, job in wf["jobs"].items():
                scripts, actions, step_gates, artifacts = set(), set(), {}, []
                if job.get("uses"):
                    actions.add(job["uses"])
                for i, step in enumerate(job.get("steps", [])):
                    title = step.get("name", step.get("id", str(i)))
                    if step.get("if"):
                        step_gates[title] = step["if"]
                    if step.get("uses"):
                        actions.add(step["uses"])
                        if "artifact@" in step["uses"]:
                            artifacts.append([step["uses"], step.get("with", {})])
                    run = step.get("run", "")
                    scripts.update(
                        re.findall(r"(?:\.github/|tests/|docker/|scripts/|tools/)[\w./-]+\.(?:py|sh|ya?ml)\b", run)
                    )
                    scripts.update(re.findall(r"(?:python3?|uv run python)\s+(?:-S\s+)?-m\s+([\w.]+)", run))
                jobs.append(
                    dict(
                        repo=REPOS[index],
                        workflow=name,
                        job=jid,
                        source=f"https://github.com/{REPOS[index]}/blob/{SHAS[index]}/{rel}",
                        events=wf["on"],
                        needs=job.get("needs", []),
                        job_if=job.get("if", ""),
                        step_if=step_gates,
                        runs_on=job.get("runs-on", ""),
                        job_inputs=job.get("with", {}),
                        matrix=job.get("strategy", {}).get("matrix", {}),
                        calls=sorted(actions),
                        scripts=sorted(scripts),
                        artifacts=artifacts,
                        outputs=sorted(job.get("outputs", {})),
                    )
                )
        status = (
            "下游专有"
            if not pair[0]
            else "上游独有" if not pair[1] else "相同" if shas[0] == shas[1] else "同名有差异"
        )
        target = name if pair[1] else "main 缺少此文件"
        rows.append([name, status, target, *triggers, PRODUCT[Path(name).stem], *shas])
    tsv(
        out,
        "workflows.tsv",
        "workflow status downstream_entry up_events down_events product_or_effect up_blob down_blob",
        rows,
    )
    (out / "workflow-jobs.jsonl").write_text("".join(packed(j) + "\n" for j in jobs))


def compare_sources(out, roots, sides):
    reg_maps = [s["registrations"] for s in sides]
    reg_rows, changes_by_file = [], {}
    for key in sorted(set(reg_maps[0]) | set(reg_maps[1])):
        path, hw = key.split("|")
        pair = [mapping.get(key) for mapping in reg_maps]

        def fields(reg):
            return {k: v for k, v in reg.items() if k not in ("filename", "backend")} if reg else {}

        a, b = map(fields, pair)
        # cluster_backends is a new registry field; it only has execution meaning on CUDA.
        keys = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        reg_rows.append([path, hw, packed(a) if a else "", packed(b) if b else "", ",".join(keys)])
        if a and b:
            comparable = [k for k in keys if k != "cluster_backends" or hw == "CUDA" and a[k] != ["kubernetes", "ray"]]
            changes_by_file.setdefault(path, set()).update(comparable)
        else:
            changes_by_file.setdefault(path, set()).add(hw + " 注册增减")
    tsv(out, "registrations.tsv", "file backend upstream_fields downstream_fields different_fields", reg_rows)
    rows = []
    for path in sorted(set(sides[0]["files"]) | set(sides[1]["files"])):
        pair = [(r / path).read_bytes() if (r / path).exists() else None for r in roots]
        if pair[0] == pair[1]:
            continue
        up, down = [s.decode() if s is not None else None for s in pair]
        row = review(path, down, up, sorted(changes_by_file.get(path, ())))
        rows.append(row + [blob(data) if data is not None else "" for data in pair])
    tsv(
        out,
        "test-files.tsv",
        "file module status change_or_coverage disposition hunks_down_to_up evidence up_blob down_blob",
        rows,
    )


def explain(key, sa, sb, a, b):
    path, hw = key.split("|")
    reasons = []
    for side, record, snapshot in (("上游", a, sa), ("下游", b, sb)):
        reg = snapshot["registrations"].get(key)
        gate = record["evidence"].get("entry_gates", {}).get(hw)
        if not reg:
            reasons.append(side + ("缺少文件" if path not in snapshot["files"] else "缺少该后端注册"))
        elif reg["disabled"]:
            reasons.append(side + "禁用：" + reg["disabled"])
        elif not record["routed"].get(key):
            if gate:
                reasons.append(side + "入口：" + gate)
            elif record["evidence"].get("error") or record["evidence"].get("gate"):
                reasons.append(side + "：" + (record["evidence"].get("error") or record["evidence"]["gate"]))
            elif key not in record["candidates"]:
                reasons.append(side + "未通过周期或标签筛选")
            else:
                reasons.append(side + "阶段被过滤或工作流缺少该 suite 入口")
        if "@changed-file" in record["routed"].get(key, ""):
            reasons.append(side + "追加已改动的 ROCm 文件")
    if a["routed"].get(key) and b["routed"].get(key) and a["routed"][key] != b["routed"][key]:
        reasons.append("执行阶段或集群后端不同")
    if a["candidates"].get(key) and b["candidates"].get(key) and a["candidates"][key] != b["candidates"][key]:
        reasons.append("注册的 home suite 不同")
    return " / ".join(reasons)


def compare_scenarios(out, sides):
    summary, delta, decisions = [], [], {}
    for scenario in json.loads((HERE / "scenarios.json").read_text()):
        sid = scenario["id"]
        a, b = [s["scenarios"][sid] for s in sides]
        decisions[sid] = [a["evidence"], b["evidence"]]
        for side, r in zip(REPOS, (a, b), strict=True):
            counts = []
            for field in ("candidates", "routed"):
                count = Counter(k.split("|")[1] for k in r[field])
                counts += [count[hw] for hw in ("CPU", "CUDA", "ROCM")]
            summary.append([sid, side, r["evidence"].get("cadence", "single-file"), *counts])
        keys = {key for r in (a, b) for mode in ("candidates", "routed") for key in r[mode]}
        for key in sorted(keys):
            ac, bc, ar, br = (
                r[m].get(key, "") for m, r in (("candidates", a), ("candidates", b), ("routed", a), ("routed", b))
            )
            if ac == bc and ar == br:
                continue
            path, hw = key.split("|")
            section = "§2 CPU" if hw == "CPU" else "§4–5 硬件"
            if sid == "release":
                section = "§7 正式发布"
            elif sid.startswith("rerun"):
                section = "§8 单文件重跑"
            reason = explain(key, *sides, a, b)
            assert reason, (sid, key)
            delta.append(
                [sid, hw, path if ac or ar else "", ac, ar, path if bc or br else "", bc, br, reason, section]
            )
    tsv(
        out,
        "scenario-summary.tsv",
        "scenario repo cadence candidate_CPU candidate_CUDA candidate_ROCM routed_CPU routed_CUDA routed_ROCM",
        summary,
    )
    tsv(
        out,
        "selection-diff.tsv",
        "scenario backend up_file up_candidate_suite up_routed_stage down_file down_candidate_suite down_routed_stage reason todo",
        delta,
    )
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("downstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    roots = [args.upstream.resolve(), args.downstream.resolve()]
    for root, expected in zip(roots, INPUT_DIGESTS, strict=True):
        check_source(root, expected)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sides = [
        json.loads(subprocess.check_output([sys.executable, "-B", str(HERE / "snapshot.py"), repo], cwd=root))
        for repo, root in zip(REPOS, roots, strict=True)
    ]
    inventory_workflows(out, roots, sides)
    compare_sources(out, roots, sides)
    compare_scenarios(out, sides)


if __name__ == "__main__":
    main()
