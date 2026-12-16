// Read-only by default. --create initializes a missing, branch-restricted deployment environment.
import { spawnSync } from 'node:child_process'
import { parseArgs } from 'node:util'

const { values } = parseArgs({ options: { repo: { type: 'string' }, create: { type: 'boolean' } } })
const repo = values.repo
const environment = 'upstream-sync'
const target = 'main'
const secret = 'SYNC_APP_PRIVATE_KEY'

function api(path, method = 'GET', data) {
  const args = ['api', 'repos/' + repo + path, '--method', method]
  if (data) args.push('--input', '-')
  const res = spawnSync('gh', args, {
    env: { ...process.env, GH_HOST: 'github.com', GH_DEBUG: '' },
    encoding: 'utf8', input: data && JSON.stringify(data), timeout: 30000,
  })
  if (res.status !== 0) {
    const status = res.stderr?.match(/HTTP [0-9]{3}/)?.[0] || res.error?.code || res.status
    throw new Error(method + ' ' + path + ' failed (' + status + ')')
  }
  return JSON.parse(res.stdout)
}

function list(path, field) {
  const entries = []
  for (let page = 1; ; page++) {
    const result = api(path + '?per_page=100&page=' + page)
    entries.push(...result[field])
    if (entries.length >= result.total_count) return entries
    if (!result[field].length) throw new Error('Incomplete response for ' + path)
  }
}

function main() {
  if (!/^[\w-]+\/[\w.-]+$/.test(repo) || ['.', '..'].includes(repo.split('/')[1])) {
    throw new Error('Supply --repo OWNER/REPO')
  }
  const meta = api('')
  const workflow = list('/actions/workflows', 'workflows').find(w => w.path === '.github/workflows/daily-upstream-main.yml')
  console.log('Repository', meta.full_name, 'default', meta.default_branch, 'admin', meta.permissions?.admin)
  console.log('Workflow', workflow?.state || 'missing', 'merge commits', meta.allow_merge_commit)
  if (meta.default_branch !== target || meta.allow_merge_commit === false) throw new Error('Check branch and merge policy')
  const root = '/environments/' + environment
  const rules = root + '/deployment-branch-policies'
  const found = list('/environments', 'environments').find(e => e.name.toLowerCase() === environment)
  if (!found) {
    if (!values.create) {
      console.log('No upstream-sync environment. Use local key mode or have an admin run --create.')
      return
    }
    if (!meta.permissions?.admin) throw new Error('Environment creation requires an administrator')
    api(root, 'PUT', { deployment_branch_policy: { protected_branches: false, custom_branch_policies: true } })
    api(rules, 'POST', { name: target, type: 'branch' })
  }
  const policy = api(root).deployment_branch_policy
  if (policy?.custom_branch_policies !== true || policy.protected_branches !== false) {
    throw new Error('Environment is not restricted to selected branches. Have an administrator review it.')
  }
  const patterns = list(rules, 'branch_policies')
  if (patterns.length !== 1 || patterns[0].type !== 'branch' || patterns[0].name !== target) {
    throw new Error('Expected exactly the main branch, with no tags or wildcards. Check settings before adding a key.')
  }
  console.log('Environment restricted to the main branch.')
  const names = list(root + '/secrets', 'secrets')
  console.log('Environment key', names.some(s => s.name === secret) ? 'present' : 'missing')
  if (list('/actions/secrets', 'secrets').some(s => s.name === secret)) {
    throw new Error('A repository-wide key with the same name is visible. Remove the broader exposure before using CI.')
  }
}

try { main() } catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
