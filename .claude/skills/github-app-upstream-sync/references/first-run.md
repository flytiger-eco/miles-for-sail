# 首次用 App 提交

只在用户要求实际同步时执行发布。准备和发布分离，避免让上游代码接触 App 凭据。

## 准备候选

1. 获取两个仓库明确指定的分支，记录 `BASE_SHA` 与 `UPSTREAM_SHA`。确认有共同祖先，检查已有同步分支、PR 和仓库保留路径。若 `git merge-base --is-ancestor "$UPSTREAM_SHA" "$BASE_SHA"` 成功，报告无更新并结束。
2. 在干净副本中从基线开始，禁用 Git hooks，使用脚本查到的机器人登录名和 noreply 邮箱。用 `git merge --no-ff --no-commit "$UPSTREAM_SHA"` 保留原始历史。区分合并冲突和其他命令错误，验证 MERGE_HEAD。仅在该临时副本内执行下面的索引操作。

```bash
git reset --quiet "$BASE_SHA" -- .github/workflows
git diff --cached --quiet "$BASE_SHA" -- .github/workflows
git ls-files -u
```

3. 仅工作流目录的冲突可由此清除，包括本地删除而上游修改的文件。其余文本冲突按工作流的证据、Copilot 和校验步骤处理。仅提供有界的三方文本、冲突标记及历史。禁用工具，不向模型提供 App 密钥或写令牌。检查每个原始冲突路径恰有一个答案、没有多余路径和残留标记、未改变其他索引项。二进制、删除、模式、符号链接、子模块或校验失败须转人工。拒绝盲选整侧版本。
4. 检查差异、变更语言语法和适用的测试。创建 merge commit，验证其父提交依次等于基线和上游。用 `git diff --quiet "$BASE_SHA" "$CANDIDATE_SHA" -- .github/workflows` 验证保留目录未改变，也兼容两端均无该目录的情况。干净同步时再用 `git merge-tree --write-tree` 独立复算并比较保留路径以外的内容。用 Git bundle 把候选传入不检出上游内容的干净发布仓库，重新核对提交和树。

## 以安装身份发布

优先使用已审核的工作流。首次没有工作流时，可从可信的本机 Node 模块导入技能中的 `withInstallation`。它在回调退出时撤销令牌。以下为只读调用示例，导入路径相对于技能目录。

```js
import { withInstallation } from './scripts/verify-app.mjs'
await withInstallation(process.env.DOWNSTREAM, process.env.APP_CLIENT_ID,
  { contents: 'read', pull_requests: 'read' }, async ({ api, info }) => {
    const branch = await api('/branches/' + encodeURIComponent(info.defaultBranch))
    console.log(info.login, branch.commit.sha)
  })
```

授权发布时将两个权限设为 `write`。回调的 `api(path, method, body)` 已限定下游仓库，`path` 从 `/pulls` 等仓库相对路径开始。仅给可信 Git 子进程设置短期 `GH_TOKEN`，禁用终端询问并清空其他凭据助手。不要让令牌进入 URL、命令行、日志、文件或外部模板。固定目标 HTTPS URL，禁用重定向。示例参数如下。

```js
const args = ['-c', 'credential.helper=', '-c', 'credential.helper=!gh auth git-credential',
  '-c', 'http.followRedirects=false', 'push', 'https://github.com/' + info.repo + '.git',
  candidate + ':refs/heads/' + syncBranch]
```

推送前检查远端基线未动，新分支名未占用。已有同步 PR 必须走旧流程的历史校验和快进追加。出现多条、分叉、人工提交或非预期修改就停止，不强推。推送后读回远端 SHA，再用 `api('/pulls', 'POST', {head: syncBranch, base: targetBranch, draft: true, title, body})`。创建响应丢失时按同仓库、同分支、同 SHA 查找原 PR，再决定是否重试。只要求提交的任务到这里结束。

## 按授权合并

只处理已验证的同步 PR。按模板的 `merge-pr` 步骤确认仓库、基线、来源分支和候选 SHA，必要时用相同安装令牌通过 GitHub GraphQL 的 `markPullRequestReadyForReview` 取消草稿状态。再读一次 PR 和目标分支，等待 GitHub 得出可合并性。调用 `api('/pulls/' + number + '/merge', 'PUT', {merge_method: 'merge', sha: candidate})`。SHA 变化、权限不足、分支规则拒绝或响应不确定时，回读状态并停止。不要换个人凭据合并。

合并 API 的 `sha` 参数只锁定 PR 头提交。目标分支若需原子校验，使用目标仓库提供该保证的受保护合并机制。验证最终合并提交的父节点依次是预期基线、候选提交。确认上游已在历史中、最终工作流树与基线相同。记录实际合并者，区分 Git 作者、PR 创建者和合并者。
