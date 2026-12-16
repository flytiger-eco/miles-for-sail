# CI 配置与调试

在可信的目标仓库根目录执行。需要 Git 2.40+、Node.js 20+、Python 3 与 PyYAML、Bash、jq、gh。操作者需有读写 Actions 的权限。App 的仓库权限见 [工作流接入](workflow.md)。发布前先审阅工作流和上游来源。CLI 会运行本机工作流中已与远端核对的发布步骤，不会运行下载包里的脚本。

```bash
SKILL="$PWD/.claude/skills/github-app-upstream-sync"
DOWNSTREAM="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
WORKFLOW=daily-upstream-main.yml
BASE_BRANCH=main
gh auth status --hostname github.com
python3 -c 'import yaml'
node "$SKILL/scripts/check-ci.mjs" --repo "$DOWNSTREAM"
```

独立安装时改用安装目录。检查仓库名、默认分支、工作流是否 active 以及是否允许 merge commit。脚本只显示相关密钥是否存在。缺少环境不影响按次签名。

## 方式一 · 每次用本机 PEM

使用本机路径作为 `KEY_PATH`。每次任选一条命令，按用户已授权的操作执行。

```bash
node "$SKILL/scripts/run-sync.mjs" --repo "$DOWNSTREAM" --key "$KEY_PATH"
node "$SKILL/scripts/run-sync.mjs" --repo "$DOWNSTREAM" --key "$KEY_PATH" --publish
node "$SKILL/scripts/run-sync.mjs" --repo "$DOWNSTREAM" --key "$KEY_PATH" --publish --merge
```

1. 脚本检查 App 身份及工作流内容。使用本机 gh 登录向 `workflow_dispatch` 发送分支及两个 false 值。不要在 Actions 表单粘贴密钥。[手动输入类型](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onworkflow_dispatchinputsinput_idtype) 中没有 secret。
2. 根据 [dispatch API](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event) 返回的确切运行 ID 等待结果。CI 负责获取上游、解决可验证的文本冲突、检查并打包。无变化时不发布。暂未合入默认分支时，若主分支已有同名手动工作流，使用 `--ref 受信任的PR分支` 预演，禁止发布。
3. 使用 `--publish` 时保持本机进程在线。它下载本次候选，重新检查双方分支、父节点、工作流目录和干净合并结果，现场签发最小权限的短期令牌，复用同一套发布步骤，退出时撤销令牌。密钥不进入候选包、运行参数和 Git 远端。仅预演时可省略 `--key`。
4. CI 成功只证明候选阶段完成。回读本机输出的 PR。若指定 `--merge`，干净同步可以直接尝试合并，包含 Copilot 处理的冲突则保留 PR 供审核。运行中断后先核实远端分支和 PR 状态，重新触发会获取新快照。

## 方式二 · 管理员配置后全部在 Actions 执行

仅在用户授权持久保存密钥后使用。管理员先确认组织规则、目标仓库和 App。在脚本报告环境缺失时，可用下列命令创建限定 main 分支的环境。已有环境不会被覆盖或放宽。

```bash
node "$SKILL/scripts/check-ci.mjs" --repo "$DOWNSTREAM" --create
```

如果权限不足，改由管理员在 Settings → Environments 新建 `upstream-sync`，设置 Selected branches and tags，只加一个 branch 类型的 `main`。不要选择所有受保护分支、标签或通配符。按需增加批准人。经脚本确认规则和密钥缺失后再写入，避免覆盖已有密钥。

```bash
gh secret set SYNC_APP_PRIVATE_KEY --repo "$DOWNSTREAM" --env upstream-sync < "$KEY_PATH"
node "$SKILL/scripts/check-ci.mjs" --repo "$DOWNSTREAM"
```

检查仓库和组织层没有同名可用副本。到 Actions → Copilot upstream main synchronization → Run workflow 选择 main。先预演，再按授权勾选 publish 和 merge。只有发布作业应拿到 App 密钥。参考 [GitHub 环境配置](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)。

## 实测验收

```bash
gh run view "$RUN_ID" --repo "$DOWNSTREAM" --json headSha,event,conclusion,jobs,url
gh run view "$RUN_ID" --repo "$DOWNSTREAM" --log-failed
APP_KEY_FILE="$KEY_PATH" node "$SKILL/scripts/verify-app.mjs" "$DOWNSTREAM" "$APP_CLIENT_ID" "$PR_NUMBER"
```

- 无更新时，生成候选作业成功，校验步骤和发布作业跳过。不要为验证制造空 PR。
- 有更新时检查候选包里的 metadata.json 和 candidate.bundle。保护路径或 SHA 不匹配则停止。工作流版本不匹配时核对 ref 和本地文件，不能自动改用另一条运行。
- 触发 404/422 时查默认分支有无同名工作流、所选 ref 的输入定义、Actions 权限和状态。环境 403 时查管理员角色。Copilot 失败时查组织策略和 `copilot-requests: write`，禁止给冲突作业注入 App 密钥。
- 使用脚本前后分别核对准备、实际推送、发布、合并的结果。规则阻止合并时保留 PR，记录准确的阶段、HTTP 状态和运行链接。不要转发未经脱敏的原始日志。
