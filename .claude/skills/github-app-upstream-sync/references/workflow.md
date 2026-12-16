# 接入工作流

仓库版本以技能目录下的 `../../../.github/workflows/daily-upstream-main.yml` 和 `../../../tests/ci/test/test_sync_upstream.py` 为准。独立分发包把这两个文件放在 `assets/` 下。迁移时先审阅模板，在目标仓库的独立 PR 中修改。不要原样启用示例仓库的参数。

## 迁移清单

- 核对源和目标仓库、默认分支、允许的同步来源、保留目录、现有跟踪 Issue、固定同步分支和旧版分支前缀。替换模板中的仓库判断、来源 URL、目标 URL 校验、测试样例和标题。示例假设两边均为公开的 main 分支。切换分支时同步核对检出、fetch refspec、元数据、PR base、分支保护和环境规则。私有上游另配只读抓取凭据，避免将下游写令牌发给上游。
- 用验证脚本返回的 `clientId`、`login` 和 `email` 配置 App 令牌步骤和 Git 身份。安装到目标仓库，确认 Contents 和 Pull requests 写权限。模板向跟踪 Issue 报告异常，因此还要 Issues 写权限。如果不采用跟踪 Issue，连同相关引用、评论和权限一起移除。
- 启用 merge commit。按组织策略检查 CLA 和其他保护规则是否允许该 App 合并。保留原作者。无需为了同步给 App 扩大工作流修改权限。部署 YAML 的身份若无 Workflows 写权限，通过用户授权的维护者提交这次配置变更。
- 按 [CI 配置与调试](ci.md) 选择本机按次签名或受保护环境。App 发布的同仓库 PR 可能触发有密钥或自托管运行器的 CI。先核查下游 CI 的信任边界，对未审核的上游代码设置审批，发布前审阅候选包和提交范围。

- 保持 `workflow_dispatch` 单一触发器，两个开关默认关闭。生成候选的作业只有代码读取和 Copilot 请求权限，发布作业独占环境密钥。确认组织允许 [Copilot CLI 使用 GITHUB_TOKEN](https://docs.github.com/en/copilot/how-tos/copilot-cli/use-copilot-cli-in-actions)。模板面向 Linux runner，需要 Git、Bash、Python 3.10+、jq、gh 和 Node.js。按项目调整 Python AST 校验与测试。
- 验证 YAML、内嵌 Shell 和 Python。示例测试需要 pytest、PyYAML 和 jq。移植到其他项目时删除 Miles 专用的 `register_cpu_ci` 导入和调用，按测试文件位置调整 `WORKFLOW` 路径。用临时仓库覆盖无更新、干净合并、工作流增加或删除、文本冲突、无效回答、重复发布、快进追加和发布后分支被替换。区分模拟回答与真实 Copilot 调用。确认默认分支上已安装新工作流，再预演、按授权发布和合并。

## 判断故障

| 现象 | 检查项 |
| --- | --- |
| App JWT 验证失败 | 检查本机时间、App 身份、PEM 格式和公钥指纹。先读 GitHub 响应，勿直接认定私钥过期 |
| 安装查询失败或令牌请求返回 422 | 仓库选择、安装是否暂停、已批准的权限与请求范围 |
| 推送工作流被拒 | 部署者的 Workflows 权限或 OAuth workflow 范围，以及同步是否意外改变了受保护目录 |
| CLA 仍在等待或 PR 为 BLOCKED | 查看原始作者、分支规则和实际合并 actor。App 创建 PR 并不保证合并权限 |
| 发布失败或重复运行 | 检查已有 PR、远端分支、基线及每个合并的父节点。结果不确定时先核实再重试 |
