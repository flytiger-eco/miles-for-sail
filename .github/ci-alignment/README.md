# Miles 上下游 CI 差异报告

本次基线为上游 [radixark/miles@4998bbe87](https://github.com/radixark/miles/commit/4998bbe87cfd6486f2567a9422c4b27b1f3e4708) 和下游 [flytiger-eco/miles-for-sail@9db1e56d3](https://github.com/flytiger-eco/miles-for-sail/commit/9db1e56d3d4940e196e3e1d55c4af273d0623101)。两侧默认分支均为 `main`。以下首先回答同一 PR 操作、同一周历日会选中什么。源码固定在这两个提交，Actions 启停状态另取自 2026-12-14 的只读查询。[设置快照](actions-state.tsv)

## PR 的触发与测试范围

表中数字是静态选测得到的唯一“文件 × 硬件”数，顺序为 **CPU / CUDA / ROCm**。将同一事件、目标分支、标签和变更路径交给两侧各自的注册器、选测器及阶段过滤器，再应用本仓库的工作流入口条件。表格假设所需授权和前置作业均成功。下游 CUDA 列反映源码中仍指向 H100/H200/B200 的计划，Zhenwu-M890 的执行覆盖须由后续实机记录确认。[场景输入](scenarios.json) · [逐文件差异](selection-diff.tsv)

| 操作或输入 | 上游 | 下游 main | 对齐时需要处理的差异 |
|---|---:|---:|---|
| 新开或更新一个无标签的 main PR | 1,157 / 0 / 0 | 1,140 / 0 / 0 | Stage A 均为 4 个 CPU 分片。相差的 17 个文件为 16 个 fast UT 加 1 个 CI 锁测试。 |
| 加上 `run-ci-megatron` | 1,161 / 67 / 34 | 1,144 / 66 / 0 | 上游 Stage B 依赖 Stage A、按选测结果启动 4 个分片。下游 Stage B 单作业依赖策略不同，空选集也会启动。 |
| 移除最后一个领域标签 | 1,157 / 0 / 0 | 0 / 0 / 0 | 上游订阅 `unlabeled` 并重新选测。下游 `pr-test.yml` 未订阅该动作。 |
| 无标签，仅改文档 | 1,157 / 0 / 0 | 1,140 / 0 / 0 | 加上显式 `run-ci-megatron` 后，两侧结果均回到领域标签一行。路径过滤会保留显式请求的阶段。 |
| `run-ci-image`，改 Dockerfile | 1,248 / 166 / 87 | 1,231 / 158 / 0 | 下游有 160 条 CUDA 候选，其中 2 个文件的 4 卡 B200 suite 在其工作流中无入口。 |
| `run-ci-all`，改共享训练代码 | 1,248 / 185 / 91 | 1,231 / 175 / 0 | 下游同样有 2 个 CUDA 候选找不到阶段。下游额外选中 `test_dumper.py`，上游已把它登记为 nightly。 |
| 非默认目标分支，无标签 | 0 / 0 / 0 | 0 / 0 / 0 | 两侧 PR 主流程均要求显式 opt-in。加上领域标签后可查 `stacked-opt-in`。 |
| 关闭 PR | 0 / 0 / 0 | 0 / 0 / 0 | 两侧均停止新的阶段选测。上游还在已合入时取消单文件测试，下游 main 缺少此工作流。 |

**优先处理三个差异。** 一是主流程订阅的 PR 动作和 Stage B 的依赖、分片。二是无标签 Stage A 缺少的 17 个文件。三是把带标签 PR 选中的可移植硬件测试接到 Zhenwu-M890。下游 ROCm 入口的 Actions 状态是 `disabled_manually`。上游涉及 MI350、TPU 等专属能力的注册需要保留映射依据。[上游 PR 工作流](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/.github/workflows/pr-test.yml) · [下游 PR 工作流](https://github.com/flytiger-eco/miles-for-sail/blob/9db1e56d3d4940e196e3e1d55c4af273d0623101/.github/workflows/pr-test.yml)

PR 的其他检查也存在入口差异。上游会在 opened、synchronize、reopened、ready_for_review 运行 Miles wheel 安装验证，下游 main 无 `wheel-smoke.yml`。下游 `ppu-docker-build.yml` 还会在面向 main 的 PR 上检查镜像输入。它的构建 job 由 `docker/**` 和已登记 SAIL 外部输入决定。fork 镜像、lint、镜像清理、受信 CI 授权等入口的事件、条件和调用关系均已按 job 列出。[工作流清单](workflows.tsv) · [逐作业证据](workflow-jobs.jsonl)

## Nightly 与 weekly 的触发与测试范围

PR Test 主流程在两侧都于 **北京时间 23:00（15:00 UTC）** 定时。按同一个周历日比较后，显著差异出现在周日。下表单列 CPU / CUDA。上游 ROCm nightly 由外部 SGLang 流程承担，下游 ROCm 工作流停用，这两部分均未计入本地主流程。[逐日结果](scenario-summary.tsv) · [上游周期策略](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/ci_policy.py) · [上游 ROCm 说明](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/docs/developer/ci/platforms/rocm.md)

| 北京时间 | 上游周期与选测 | 下游周期与选测 | 对齐点 |
|---|---|---|---|
| 周一、三、五 | nightly，1,248 / 185，优先 Kubernetes | nightly，1,231 / 174，Ray | 按文件记录集群后端。上游阶段或测试仅支持单一后端时，依照共同支持的后端运行。 |
| 周二、四 | nightly，1,248 / 185，优先 Ray | nightly，1,231 / 174，Ray | 对照逐文件清单核对领域、nightly 专属注册及其阶段。 |
| 周六 | weekly，1,248 / 197，优先 Ray | weekly，1,231 / 184，Ray | 纳入长测和 nightly 专属注册，逐项登记在 PPU 上所需的卡数与资源。 |
| 周日 | weekly，1,248 / 34，优先 Kubernetes，略过只支持 Ray 的 CUDA 阶段 | nightly，1,231 / 174，Ray | 需同时对齐周日周期、阶段过滤和后端选择。仅修改 cron 会遗漏测试范围差异。 |

另有独立的周期工作。上游 TPU 在北京时间 20:00（12:00 UTC）运行独立的 9 组 launcher，PR 由 `run-ci-tpu` 等条件选择。它们不属于 Python 测试注册数。上游还按小时检查依赖 wheel，两侧都有开发镜像和 runner 统计的定时入口。下游专用 `daily-upstream-main.yml` 在此提交声明 push 与手动入口。完整事件与 cron 保留在作业明细。[TPU 矩阵](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/.github/workflows/pr-test-tpu.yml#L77-L127) · [逐作业证据](workflow-jobs.jsonl)

## 范围清点与数据入口

| 要核实的问题 | 核对结果和证据 |
|---|---|
| 工作流是否有下游对应入口 | [workflows.tsv](workflows.tsv) 含上游 30 个及下游专有的 2 个。上游 30 个中，7 个内容一致、15 个同名有差异、8 个在下游 main 缺失。每行有两侧 Git blob ID、对应文件及预期产物或作用。 |
| 谁调用谁，受什么条件限制 | [workflow-jobs.jsonl](workflow-jobs.jsonl) 每行一个 job，共上游 82 个、下游 53 个。可按 workflow、job 检索事件及类型、job/step 条件、needs、runner、矩阵、调用的工作流/action、可识别的脚本、输出和 artifact。脚本内部的条件以固定 SHA 的源码为准。Actions 列表可能还保留其他分支的文件。 |
| 哪些测试文件缺失或内容不同 | [test-files.tsv](test-files.tsv) 列出 22 个上游独有文件和 244 个共有但内容不同的文件。四个发现目录共 1,482 / 1,460 个文件。22 个缺口为 fast 16、CI 1、fast-gpu 1、E2E 4，每行有负责模块、测试目的和后续阶段。 |
| 哪些共有测试改变了覆盖 | 同一表比较可执行 AST、断言和指标检查、参数化、跳过条件和注册字段，附上下游两侧的差异行号、符号或代码片段及 blob ID。244 个中有 3 个去除注释和文档字符串后 AST 一致。类别允许重叠。动态夹具、被调用实现和真实 skip 数仍需在执行阶段核验。 |
| 同一文件在哪些后端登记 | [registrations.tsv](registrations.tsv) 每行一个文件和后端。上游共有 1,601 条，CPU 1,248/1,248、CUDA 197/231、ROCm 115/122 启用，41 条原始禁用原因可逐条检索。下游共有 1,579 条，CPU 1,231/1,231、CUDA 186/226、ROCm 115/122 启用。两侧字段含 suite、标签、周期、估时、硬件和禁用原因。 |
| 给定输入选中了什么 | [scenarios.json](scenarios.json) 定义 26 组输入。[scenario-summary.tsv](scenario-summary.tsv) 分列注册候选和经入口筛选后的文件数。[selection-diff.tsv](selection-diff.tsv) 每行是一个场景和一个后端上的文件差异，列出两侧路径、候选 suite、可达阶段、原因与待办归属。两侧集合及阶段完全相同时省略该行。 |
| 为什么某次输入为零或为何改变周期 | [decisions.json](decisions.json) 每个场景按上游、下游顺序记录解析出的 cron、标签、周期、过滤阶段、入口条件或单文件命令的解析结果。fork 样例假定所需的人为批准已得到，`--hw ppu` 是探测输入，两个快照都未提供该选项。 |

下游 main 缺少的 8 个上游文件为 `_run-ci-k8s.yml`、`_run-ci-b200.yml`、`_run-ci-b200-batch.yml`、`pr-test-tpu.yml`、`build-wheels.yml`、`wheel-smoke.yml`、`release-wheel.yml` 和 `cancel-merged-file-ci.yml`。其中有 PR 检查、可复用执行器和定时或手动流程，适用的触发条件各不相同。[工作流清单](workflows.tsv)

## 如何复查

以下命令从不可变提交取源码，使用 Python 3.12 和 Ruby 自带的 YAML 解析器。在仓库根目录运行。生成器核验所读测试目录和工作流目录的内容指纹，在两个独立进程中调用各自版本的选测代码。命令只生成本地报告。

```bash
set -eu
audit=$(mktemp -d)
up_sha=4998bbe87cfd6486f2567a9422c4b27b1f3e4708
down_sha=9db1e56d3d4940e196e3e1d55c4af273d0623101
mkdir "$audit/up" "$audit/down"
gh api "repos/radixark/miles/tarball/$up_sha" > "$audit/up.tgz"
gh api "repos/flytiger-eco/miles-for-sail/tarball/$down_sha" > "$audit/down.tgz"
test "$(gzip -dc "$audit/up.tgz" | git get-tar-commit-id)" = "$up_sha"
test "$(gzip -dc "$audit/down.tgz" | git get-tar-commit-id)" = "$down_sha"
tar -xzf "$audit/up.tgz" --strip-components=1 -C "$audit/up"
tar -xzf "$audit/down.tgz" --strip-components=1 -C "$audit/down"
python3.12 -B .github/ci-alignment/compare.py "$audit/up" "$audit/down" "$audit/out"
for table in "$audit/out"/*; do
  cmp "$table" ".github/ci-alignment/$(basename "$table")"
done
```

查某一项时，在 `selection-diff.tsv` 过滤 `scenario=main-pr` 就能得到缺少的 17 个 Stage A 文件。过滤 `sun` 可以定位周日改变阶段、改变后端或只在一侧可达的文件。`test-files.tsv` 的行号方向为“下游 → 上游”，可用 `git diff --no-index -- "$audit/down/$file" "$audit/up/$file"` 查看任一文件的完整差异。重现设置快照的只读入口为两仓的 `GET /repos/{owner}/{repo}/actions/workflows?per_page=100`。快照日之后的设置变化应另记日期。

本次核对止于静态选测和工作流定义。pytest 参数化后的实际用例数、runner 排队与可用卡数、NAS 权限、运行时 skip、通过率和精度结果属于后续执行验收。
