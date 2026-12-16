---
name: github-app-upstream-sync
description: 用 GitHub App 验证身份、同步 Git 上游到下游仓库、复用同步 PR 并按授权合并。适用于首次实跑、迁移手动 daily-sync 工作流、用 Copilot 处理文本冲突，或排查 App 权限与 CLA 状态。
---

# GitHub App 上游同步

先区分三个目标。验证身份只读，发布会推送同步分支和创建或更新 PR，合并会改动目标分支。按用户已授权的范围执行。发布授权不包含合并，合并同步 PR 也不意味着可以合并修改工作流的 PR。

## 找到现场配置

从 Git 远端、目标分支、已有同步工作流和最近一次成功的同步 PR 识别上下游仓库、分支、跟踪 Issue、App、保留路径和合并策略。记录两端完整提交 SHA。分支正在被其他人使用时，采用干净的独立副本。保留已存在的人工改动。

- 只查私钥或历史合并身份时，运行下面的验证脚本即可。
- 已有符合要求的工作流时，先读 [CI 配置与调试](references/ci.md)。优先按次使用本机密钥，无需把 PEM 上传到 GitHub。
- 首次要用 App 实际提交，或工作流尚未上线时，先读 [首次同步](references/first-run.md)。
- 为其他仓库接入时，先读 [工作流接入](references/workflow.md)。以仓库现有策略为准。

## 验证身份

从可信的技能目录运行，使用 Node.js 20 或更新版本。把 `APP_KEY_FILE` 指向用户指定的本机 PEM 文件，仅传路径。不要粘贴、打印、提交或复制私钥到仓库。不要启用调试追踪。

```bash
APP_KEY_FILE="$KEY_PATH" node scripts/verify-app.mjs "$DOWNSTREAM" "$APP_CLIENT_ID"
APP_KEY_FILE="$KEY_PATH" node scripts/verify-app.mjs "$DOWNSTREAM" "$APP_CLIENT_ID" "$PR_NUMBER"
```

`DOWNSTREAM` 取 `owner/repo`。也可以用数字 App ID。脚本仅访问 github.com 的官方 API，在本机签名，申请限单仓库的只读令牌并在结束时撤销。输出包含安装授权、机器人名称和邮箱，以及可选 PR 的作者、实际合并者和父提交。先核实登录名及仓库。只读令牌申请成功无法验证写权限或规则豁免。

## 手动运行

在目标仓库根目录运行，`SKILL` 指向可信的技能目录，`DOWNSTREAM` 取 `owner/repo`。先核对默认分支上的工作流版本。手动触发使用操作者的 gh 登录，发布和合并使用独立 App 令牌。

```bash
node "$SKILL/scripts/check-ci.mjs" --repo "$DOWNSTREAM"
node "$SKILL/scripts/run-sync.mjs" --repo "$DOWNSTREAM" --key "$KEY_PATH"
```

上面仅预演。获得发布授权后给第二条命令加 `--publish`，同时获得合并授权时再加 `--merge`。两种写入都在本机完成。不要把 PEM、JWT 或令牌放进 workflow_dispatch 参数。触发后保持终端在线。已有受保护环境时也可直接用 Actions 界面。

| 目标 | publish | merge | 预期结果 |
| --- | --- | --- | --- |
| 预演 | false | false | 无更新时结束，有更新时校验并生成候选包 |
| 发布 | true | false | 创建或更新一条同步 PR，新增 PR 默认为草稿 |
| 已授权直接合并 | true | true | 仅对无需 Copilot 解决冲突的候选，以 App 身份执行合并 |

```bash
gh workflow run "$WORKFLOW" --repo "$DOWNSTREAM" --ref "$BASE_BRANCH" -f publish=false -f merge=false
gh run list --repo "$DOWNSTREAM" --workflow "$WORKFLOW" --event workflow_dispatch --limit 5
gh run watch "$RUN_ID" --repo "$DOWNSTREAM" --exit-status
```

按目标替换两个布尔值，核对 run 的事件、时间、分支和提交。预演本身可能调用 Copilot。重跑可能取到更新的上游版本，用户只授权某个 SHA 时必须锁定该 SHA。不要在失败后循环发布或绕开仓库限制。

## 核验结果

回读同步 PR 的作者、分支和提交，确认身份与授权范围一致。若执行合并，回读 `merged`、`merged_by` 和 `merge_commit_sha`，核对两个父提交、上游可达性和保留目录。分别报告 CLA、其他 CI 和实际合并结果。保留原作者后 CLA 可能仍为 pending，能否放行取决于目标仓库和组织对实际合并者的规则。

输出应包含上下游版本、PR 或运行链接、是否动过目标分支、是否真实调用过 Copilot、尚需配置的权限。不要泄露令牌、签名和密钥路径。
