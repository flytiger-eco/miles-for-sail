# miles-for-sail CI 对齐待办清单

本计划优先对齐 PR 的触发与选测，以及 nightly、weekly 的周期、执行后端和测试范围。第 1 节的静态核对已完成。后续以第 2、3 节的场景和第 4、5 节的 Zhenwu-M890 实机记录验收。[PR 与定时 CI 差异报告](ci-alignment/README.md)

本文以 2026-12-14 核对的上游 `4998bbe87` 和下游 `9db1e56d3` 为基线。下文数字来自源码，代表该快照的文件或候选注册数。勾选涉及执行的待办时，附上对应提交和运行记录。[上游工作流快照](https://github.com/radixark/miles/tree/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/.github/workflows) · [下游工作流快照](https://github.com/flytiger-eco/miles-for-sail/tree/9db1e56d3d4940e196e3e1d55c4af273d0623101/.github/workflows)

## 1. 先生成可复查的差异报告

- [x] 固定报告对应的两个 Git SHA，分别用各自版本的注册器、标签策略和变更路径规则生成结果。报告保留输入事件、目标分支、标签和变更文件，以便复现。
  - 固定上游 `4998bbe87` 和下游 `9db1e56d3`，已用两侧原始选测器重放 26 个场景，覆盖加减标签、fork、缺少 diff 以及周一至周日。[场景输入](ci-alignment/scenarios.json) · [复现步骤](ci-alignment/README.md#如何复查)
- [x] 逐个登记上游 main 的 30 个工作流，记录触发事件、仓库条件、被调用的工作流或脚本、runner、产物和下游对应入口。基线有 7 个同名同内容、15 个同名有差异、8 个下游缺失。
  - 核实上游 30 个工作流和下游专有的 2 个，按 job 保留条件、runner、调用、产物和源码链接。下游 ROCm 工作流的查询状态为 `disabled_manually`。[工作流对照](ci-alignment/workflows.tsv) · [作业明细](ci-alignment/workflow-jobs.jsonl)
- [x] 比较四个自动发现目录的唯一测试路径。上游/下游分别为 `tests/fast` 1,196/1,180、`tests/ci` 45/44、`tests/fast-gpu` 48/47、`tests/e2e` 193/189。为上游独有的 22 个文件各建一行，填入负责模块和处置依据。
  - 22 个上游独有文件均已登记负责模块和处置依据。其中 16 个 fast UT 和 1 个 CI 测试构成无标签 PR 的 17 个 Stage A 缺口，另有 1 个 fast-gpu 和 4 个 E2E。[文件明细](ci-alignment/test-files.tsv)
- [x] 检查 244 个两侧内容不同的共有测试文件，标出改变断言、参数化用例、跳过条件、硬件要求或阶段注册的差异。仅格式或路径适配的文件注明原因。
  - 244 个共有文件已逐文件比较源码与注册字段，保留两侧行号和改动证据，其中 3 个去除注释与文档字符串后 AST 一致。[分类与逐文件证据](ci-alignment/test-files.tsv)
- [x] 展开上游 1,601 条注册，给每条记录保留文件、后端、suite、标签、周期和禁用原因。按 CPU 1,248/1,248、CUDA 197/231、ROCm 115/122 的“启用数/总数”核对，逐条保留 41 个禁用原因。
  - 已展开上游 1,601 条、下游 1,579 条注册。41 条上游禁用原因均保留原文，可以按文件、后端及 suite 复核。[注册对照](ci-alignment/registrations.tsv)
- [x] 输出首份选测差异报告。每行写明场景、上游文件与阶段、下游文件与阶段、差异原因及待办归属，使任一遗漏都能从场景追到具体路径。[注册器](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/ci_register.py) · [选测策略](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/ci_policy.py)
  - 报告首页按 PR、nightly、weekly 展示结果。已定位 PR 移除标签不触发、Stage B 分片差异和周日周期不一致等问题。[差异报告](ci-alignment/README.md) · [逐场景文件对照](ci-alignment/selection-diff.tsv)

## 2. 优先修 CPU Stage A，再验收 Stage B

- [x] 对齐 `_run-cpu-ci.yml` 的托管 CPU 环境。按 #65 的修改核对 SGLang 源码依赖和 miles-dashboard 安装，在干净 runner 留下依赖解析、导入和 pytest 收集结果。[PR #65](https://github.com/flytiger-eco/miles-for-sail/pull/65)
  - 托管 Ubuntu 的四个分片都已完成依赖安装、源码导入检查并进入 pytest。分片 2 的收集错误另见下项。[运行 49254090280](https://github.com/flytiger-eco/miles-for-sail/actions/runs/49254090280)
- [ ] 处理 `test_release_wheel.py` 暴露的 `release-wheel.yml` 缺失，逐条对照依赖锁、smoke 和产物约定。验收使用 CPU 契约测试，正式发布另见第 7 节。
  - 已恢复真实的 release、smoke 和版本标签工作流。#65 的 PR wheel smoke 已通过，使用 FSDP 验证 wheel，在 SAIL 的 torch 版本升级后再启用 TorchTitan。[Wheel smoke](https://github.com/flytiger-eco/miles-for-sail/actions/runs/49254090075)
- [x] 处理 `test_build_wheels.py` 暴露的 `build-wheels.yml` 缺失，核对它读取的作业、依赖和发布条件。普通 PR 用测试验证配置，依赖包构建按其定时或手动入口验收。
  - 36 个配置契约用例在本地通过。依赖 wheel 的正式发布保留上游仓库条件。
- [x] 处理 `test_cancel_merged_file_ci.py` 暴露的 `cancel_merged_file_ci.py` 缺失，验证能识别目标 PR 的单文件运行，并覆盖其他 PR、已结束运行和重复取消。
  - 18 个取消、幂等和隔离场景在本地通过。
- [x] 核对 `test_comment_ci_command.py` 中的 `/rerun-test … --hw rocm`。保留上游语法的解析测试，单独验证下游对未启用硬件的反馈以及实际派发次数为零。
  - 上下游命令解析、镜像标签、执行参数和门禁的四个测试文件在本地合计通过 551 项。下游专用用例验证 CPU 请求派发一次、ROCm 请求零派发，错误仓库 ID 在派发前被拒绝。[修复提交](https://github.com/flytiger-eco/miles-for-sail/commit/a4654a17cc1e45e9698f84e72f6c37bf3cb289f5)
- [ ] 逐文件核对普通无标签 PR 的 Stage A。基线为上游 1,157 个、下游 1,140 个，先列出差异的 17 个路径，再核对引入测试所需的产品代码或 CI 工具。
  - 17 个上游独有文件中已移植 13 个及其产品或 CI 工具依赖。其余 4 个为 `test_torchtitan_allgather_token_dispatcher.py`、`test_torchtitan_tpu_fp8.py`、`test_tpu_sync.py` 和 `test_tpu_shared_slice.py`。按当前 SAIL torch 和硬件范围暂缓，托管整轮验收后再勾选。
  - 托管 CPU 已发现 SGLang 1.0 移除了旧 DP 参数、图像处理器开关和 `qwen25` 解析器。上游仍按源码 ref 安装 SGLang，迁移修复落在 Miles 调用、测试和启动参数。下游按相同接口更新，并保留 SAIL 的镜像配方。[上游迁移](https://github.com/radixark/miles/commit/777715600f9251e52bcfeec2afe1f0f923786a7c) · [验收日志](https://github.com/flytiger-eco/miles-for-sail/actions/runs/49256889682)
- [x] 逐标签核对 Stage B 的 91 条 CPU 注册。分别用单个领域标签、多个领域标签和无匹配标签生成预期文件集，检查同一文件在标签交集处只执行一次。
  - 使用相同输入重放 468 组标签，逐文件对比均一致。全量分片分别选中 22、23、23、23 个文件，估时分别为 1570、1570、1560、1560 秒。四片交集为空。
- [ ] 核对 `pr-test.yml` 对 Stage A/B 的分片与依赖。按上游每阶段 4 个分片检查并集覆盖全部选中文件、分片之间无重复、Stage A 失败后依赖作业按策略处理。
  - 已接好四分片和 Stage A 门禁，首轮 Stage A 失败后 Stage B 按依赖跳过。非空执行仍待下次托管验收。
- [ ] 留存一次 CPU 端到端验收结果。按文件关联 pytest 收集数、执行数、通过、失败、skip、deselect、收集错误和提前终止，能指出每个选中却未跑完的文件。[上游 CPU 分片定义](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/.github/workflows/pr-test.yml#L233-L268)

## 3. 按触发场景对齐选测范围

本节三元组顺序为 CPU / CUDA / ROCm，表示上游按标签和周期筛选后的候选注册数。实际运行集合还取决于变更路径、工作流调用、集群后端和硬件映射。[周期与标签](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/ci_policy.py) · [变更路径筛选](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/stage_selection.py)

- [ ] 验收默认分支普通 PR。无标签输入应得到 1,157 / 0 / 0。再为一个单领域标签给出具体被选中的 Stage B 和加速器文件。
- [ ] 验收 `run-ci-image`。基线为 1,248 / 166 / 87，增加一个显式领域标签后，逐文件核对新增集合和重叠集合。
- [ ] 验收 `run-ci-all`。基线为 1,248 / 185 / 91，抽验带 `nightly=True` 的注册仍受周期条件约束。
- [ ] 验收 PR 的变更路径筛选。给出只改文档、改共享训练代码和取不到 diff 的样例，对照上游列出会跳过的硬件阶段及原因。
- [ ] 验收非默认目标分支和 fork PR。分别核对默认行为、显式开启 CI 的入口、维护者批准后的作业，以及作业实际使用的 PR 提交。
- [ ] 验收 nightly。核对 1,248 / 185 / 111 个候选、长测标签过滤和工作日后端轮换，单列由外部 SGLang 流程执行的上游 ROCm nightly。
- [ ] 验收 weekly。核对 1,248 / 197 / 115 个候选，将周六 Ray 和周日支持 Kubernetes 的阶段分别列出，对单后端测试指出实际执行日。
- [ ] 验收正式 release 的选测。对照同为 1,248 / 197 / 115 的候选集合，沿上游实际调用的 CPU/CUDA 作业列出下游 CPU/PPU 对应项，并验证 release 运行不写滚动性能基线。
- [ ] 验收 `/rerun-test` 单文件模式。用一个 CPU 文件和一个 PPU 文件核对路径、PR head SHA、硬件、镜像、实际执行文件和返回给 PR 的结果。

## 4. 将硬件用例逐项映射到 Zhenwu-M890

- [ ] 为每条启用的 CUDA 和 ROCm 注册填写下游测试路径、核心断言、精度、卡数、并行拓扑和支持的集群后端。多个注册复用同一 PPU 文件时，标明该文件分别验证了哪些行为。
- [ ] 逐项认领平台专属或尚待移植的注册，记录缺少的算子、硬件特性或软件依赖，附负责人和复核条件。只有提供 PPU 实际运行记录后才标记为已覆盖。
- [ ] 评估缺少的 fast-gpu 用例 `test_torchtitan_host_adamw.py`，核对主机优化器的状态和数值断言，给出对应 PPU 快速 UT 或阻塞原因。
- [ ] 评估四个缺少的 E2E 文件。分别记录 Kimi K3 NVFP4、SGLang session routing/replay、Ray 与 Kubernetes 两个 backend parity 文件的模型、输入、断言和可执行平台。
- [ ] 对照 `_run-ci.yml` 的 Hopper 阶段，为 2/4/8 卡用例核实 Zhenwu-M890 所需资源和并行组。用运行日志确认各 rank 实际使用的设备。
- [ ] 对照上游 `_run-ci-k8s.yml`，用同一条支持双后端的测试分别验收 Ray 和 Kubernetes 的启动、数据访问、结果断言及作业退出。
- [ ] 对照 `_run-ci-b200.yml` 和 `_run-ci-b200-batch.yml`，检查按文件申请卡数、分批调度和取消后的资源释放。把缺少的 `test_gpu_job_lock.py` 纳入并发占卡验收。
- [ ] 核对 `pr-test-rocm.yml` 和 `_run-ci-rocm.yml` 的入口与调用方。在保留文件、下游停用 ROCm 的约束下，分别验证 PR、定时、手动和单文件入口均不会排入 AMD runner。
- [ ] 逐项评估 `pr-test-tpu.yml` 的 9 个 launcher 组合，记录训练模式、精度、并行方式及 PPU 对应验证或 TPU 专属原因。[上游 TPU 矩阵](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/.github/workflows/pr-test-tpu.yml#L77-L127)
- [ ] 将 810E 分支的 16 条 pytest 命令与注册清单求差集，特别核对 3 个顶层测试、3 个 fast-gpu 文件以及独立的 12 个手动测试，逐项记录下游现有覆盖和适用入口。[810E 测试命令](https://github.com/flytiger-eco/miles-for-sail/blob/e1b463b1f14fd9368e60894b7f4f38efaa542ade/.github/scripts/ppu/run_test_cases.sh#L79-L96) · [测试发现范围](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/tests/ci/test/test_ci_discovery_coverage.py)
- [ ] 展开 810E 命令中的每个 `--ignore`、`--deselect` 和 `-k`，记录受影响的文件或 pytest 用例、原始原因，以及在 Zhenwu-M890 上恢复或保留排除的依据。

## 5. 接通 Zhenwu-M890 runner 和实机测试

- [ ] 核实下游 runner 的实际标签、可用节点、每节点卡数、驱动、SAIL SDK 和容器设备可见性，留下机器清单及探测结果。
- [ ] 核实模型、数据、编译缓存的路径和读写权限。810E 已配置宿主机 `/wl_nas` 到容器 `/mnt/wl_nas`，在 Zhenwu-M890 容器内用测试账号读取一个真实样本后再确定挂载配置。[810E 挂载定义](https://github.com/flytiger-eco/miles-for-sail/blob/e1b463b1f14fd9368e60894b7f4f38efaa542ade/.github/workflows/ppu-linux-810-test.yml#L32-L39)
- [ ] 为 PPU 指定自己的硬件选项，在评论解析、授权、工作流输入、runner 路由和测试执行器中使用同一值。用一次单文件重跑验证整条链路。
- [ ] 在 Zhenwu-M890 上验收一个快速 UT，记录被测 PR SHA、镜像 digest、卡数、pytest 用例和设备断言，确认测试实际走 PPU 路径。
- [ ] 在 Zhenwu-M890 上验收一个训练 E2E，保留模型与数据版本、并行配置、训练指标和断言结果。
- [ ] 依据实测耗时为 PPU 用例安排分片和超时，并用取消、超时和重试样例确认占用的设备与临时作业被释放。
- [ ] 按第 3 节逐步开放已验证的 PPU 用例，分别保存 PR、nightly、weekly、release 及文件重跑的实际执行清单，列出仍待移植的条目。

## 6. 验收 Docker 与 Python 包构建

- [ ] 为下游 `ppu-docker-build.yml` 验收四种输入。修改 `docker/**`、已登记 SAIL 外部输入发生变化、无关变动、缺少比较基线，预期分别为重建、重建、跳过、保守重建。[下游构建条件](https://github.com/flytiger-eco/miles-for-sail/blob/9db1e56d3d4940e196e3e1d55c4af273d0623101/.github/workflows/ppu-docker-build.yml)
- [ ] 对照 `_build-pr-ci-image.yml` 验证同仓 PR 的镜像选择。登记构建或复用的原因、镜像 digest 和实际 checkout 的 PR SHA，使仅改测试的 PR 也能测到本次修改。
- [ ] 对照 `build-fork-ci-image.yml` 验收 fork PR，记录谁可以授权构建、产物写到哪里，以及未经授权时 PR 获得的反馈。
- [ ] 对照上游 `docker-build.yml` 验收 main 的开发镜像，核对 SAIL 配方和架构、GHCR 目标仓库、`dev-sail` 与时间戳标签，以及这些标签对应的 digest。
- [ ] 对照 `docker-pr-tag-cleanup.yml` 验收 PR 关闭后的镜像清理，检查目标 PR 标签、其他 PR 标签及同一 digest 上保留的开发或版本标签。
- [ ] 为 `build-wheels.yml` 中的 SGLang、router、INT4 QAT 和 Transformer Engine 分别登记 PPU 依赖来源、版本及构建条件，注明哪些由 SAIL 镜像或外部包提供。
- [ ] 对齐 `wheel-smoke.yml` 的 PR/main 包验证。构建 Miles wheel 和 sdist，将产物安装到干净环境，在源码目录外验证导入和适用训练后端的参数解析。

## 7. 验收手动镜像预发布与正式发版

- [ ] 验收 #65 的 `release-sail.yml` 手动入口。分别选择 `dev-sail` 和 `dev-sail-YYYYMMDDHHMM`，确认版本输入如 `0.1.2+v0.1.0-rc.1` 对应 GHCR 标签 `0.1.2-v0.1.0-rc.1-sail`，源与目标的 manifest digest 相同。[#65 手动入口](https://github.com/flytiger-eco/miles-for-sail/blob/29ba92cced7ef9c806720665b254665603726eca/.github/workflows/release-sail.yml)
- [ ] 验收镜像晋级的重复执行和失败场景。同名同 digest 可重试成功，同名不同 digest 或不存在的源标签应失败。核对本次操作只增加版本化 GHCR 标签，Docker build、Git tag 和 GitHub Pre-release 的创建次数均为零。
- [ ] 对齐 `release-branch-cut.yml` 的候选提交与依赖锁，记录 release 分支、被测 SHA、候选镜像 digest 及 CPU/PPU 的 `release-ci` 结果。
- [ ] 对齐 `release-tag.yml` 的放行条件，验证成功结果属于准备打正式标签的提交，并验证缺少结果或结果过期时的行为。
- [ ] 为 `release-docker.yml` 确定下游正式镜像的仓库和版本规则，核对发布结果可追溯到对应 Git tag、依赖锁和镜像 digest。
- [ ] 为 `release-wheel.yml` 确定下游包名、版本和发布位置，核对待发布的 wheel 与 sdist 就是通过 smoke 的那一份。
- [ ] 逐一核对正式发布入口的仓库判断和凭据作用域，用上下游仓库各一组输入验证目标仓库、目标包和写权限。[上游发布流程](https://github.com/radixark/miles/blob/4998bbe87cfd6486f2567a9422c4b27b1f3e4708/docs/developer/ci/04-release.md)

## 8. 核对评论、运维及仓库侧门禁

- [ ] 验收 `approve-trusted-ci.yml`，用首次贡献的 fork PR 和受信贡献者 PR 分别核对批准权限、触发作业及后续提交的行为。
- [ ] 验收 `comment-ci-command.yml` 与 `run-ci-file.yml`，分别检查有效命令、无效硬件、无权限用户和过期提交，确保 PR 能看到与实际派发一致的结果。
- [ ] 验收 `cancel-merged-file-ci.yml` 的合入事件，在目标 PR 和另一 PR 同时有单文件作业时，核实只取消目标 PR 中符合条件的运行。
- [ ] 核对 `pre-commit.yml` 和 `bot-slash-lint.yaml`，用同一处格式问题确认 PR 检查与评论命令实际调用的 hooks 和结果反馈。
- [ ] 核对 `bot-bump-miles-version.yml` 和 `bot-cherry-pick.yml` 的目标分支、触发权限及下游版本格式，记录各自适用的发版维护步骤。
- [ ] 核对 `ci-lark-notify.yml` 的定时运行筛选、重试和通知路由，用 dry-run 验证下游失败信息包含对应作业链接。
- [ ] 核对 `neon-access.yml` 和性能历史读写入口，确定 Zhenwu-M890 的基线维度、写入周期和可访问数据的作业，并验证单文件重跑不会写入滚动基线。
- [ ] 核对 `runner-utilization.yml` 是否识别 PPU runner 标签，验证报告能给出实际 Zhenwu-M890 资源使用情况，并记录统计中缺少的指标。
- [ ] 核对下游专用 `daily-upstream-main.yml`，用一次上游工作流或注册规则变化的样例，明确同步到哪个分支，以及何时应重新生成第 1 节的报告。
- [ ] 查明上游 Actions 另有登记的六个工作流来自哪个分支、最近用途及是否仍适用，逐一登记 `docker-build-pr.yml`、`gpu-lock-probe.yml`、`publish-pypi.yml`、`publish-testpypi.yml`、`tmp-verify-feedback-perms.yml`、`tpu-contract.yml`。[上游 Actions](https://github.com/radixark/miles/actions)
- [ ] 核实上下游仓库及组织设置里的 CodeQL、Dependency Graph、Copilot、CLA、安全扫描和分支 ruleset，记录每项检查的来源、是否必需以及可核实的证据。[下游 Actions](https://github.com/flytiger-eco/miles-for-sail/actions)

## 9. 合入前的总验收

- [ ] 用相同输入重放第 3 节各场景，逐文件验收 CPU 范围。每个差异都有已验证的修复，或有明确适用条件和负责人的例外。
- [ ] 对每个上游硬件注册和 TPU launcher 核对 PPU 运行记录或未覆盖原因，分别列出已验证、待移植与平台专属项，可按卡数、后端和周期查阅。
- [ ] 汇总下游 main 拟要求的检查名，标明每 PR 必需、按标签或路径触发、定时运行、手动发布这四类入口，核实分支保护引用的是实际产生的检查。
- [ ] 用一个 PR 和一个版本各做一次追溯，从 SHA 或版本找到选测报告、实际结果、runner、镜像 digest 及适用的包产物，登记仍未验收的项目。
