// Dispatch a read-only Actions run. The operator's PEM is used only on this machine.
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'
import { parseArgs } from 'node:util'
import { withInstallation } from './verify-app.mjs'

const filename = 'daily-upstream-main.yml'
const workflow = '.github/workflows/' + filename
const opts = parseArgs({ options: {
  repo: { type: 'string' }, ref: { type: 'string', default: 'main' },
  key: { type: 'string' }, publish: { type: 'boolean' }, merge: { type: 'boolean' },
} }).values
const repo = opts.repo
const url = 'https://github.com/' + repo + '.git'
const env = { ...process.env, GH_HOST: 'github.com', GH_PROMPT_DISABLED: '1' }
delete env.APP_KEY_FILE
delete env.GH_DEBUG

function requireTrue(condition, message) {
  if (!condition) throw new Error(message)
}

function run(bin, args, options = {}) {
  const result = spawnSync(bin, args, { env, encoding: 'utf8', timeout: 180000, ...options })
  if (result.status !== 0) {
    // No command line, credential values or child output in exceptions.
    const status = result.stderr?.match(/HTTP [0-9]{3}/)?.[0] || result.error?.code || result.status
    throw new Error(bin + ' ' + args[0] + ' failed (' + status + ')')
  }
  return result.stdout?.trim()
}

function github(path, body) {
  const args = ['api', '-H', 'X-GitHub-Api-Version: 2026-03-10', 'repos/' + repo + path]
  if (body) args.push('--method', 'POST', '--input', '-')
  return JSON.parse(run('gh', args, { input: body && JSON.stringify(body) }))
}

function loadWorkflow() {
  const source = readFileSync(workflow)
  const hash = createHash('sha1').update('blob ' + source.length + '\0').update(source).digest('hex')
  // Parse away from the checkout so it cannot shadow PyYAML with a local module.
  const parsed = run('python3', ['-E', '-c',
    'import json,sys,yaml; print(json.dumps(yaml.safe_load(sys.stdin)))'],
  { input: source, cwd: '/', env: { HOME: env.HOME, PATH: env.PATH } })
  const config = JSON.parse(parsed)
  const steps = Object.fromEntries(config.jobs.publish.steps.map(step => [step.id, step]))
  return { hash, config, steps }
}

async function prepare(hash) {
  const head = github('/branches/' + encodeURIComponent(opts.ref)).commit.sha
  requireTrue(github('/contents/' + workflow + '?ref=' + head).sha === hash,
    'Local workflow differs from the selected branch. Review and use the matching version.')
  const event = github('/actions/workflows/' + filename + '/dispatches',
    { ref: opts.ref, inputs: { publish: false, merge: false } })
  const id = event.workflow_run_id
  requireTrue(Number.isSafeInteger(id), 'No run ID returned. Check Actions before retrying.')
  console.log('Actions', event.html_url)
  const path = '/actions/runs/' + id
  for (let i = 0; i < 360; i++) {
    await wait(10000)
    const job = github(path)
    requireTrue(job.head_sha === head && job.head_branch === opts.ref && job.event === 'workflow_dispatch'
      && job.path === workflow && job.run_attempt === 1, 'Unexpected workflow revision or attempt')
    if (job.status !== 'completed') continue
    requireTrue(job.conclusion === 'success', 'Actions run ended with ' + job.conclusion)
    const artifacts = github(path + '/artifacts')
    if (!artifacts.total_count) {
      const jobs = github(path + '/jobs').jobs
      const merge = jobs.find(j => j.name === 'merge')
      requireTrue(merge?.conclusion === 'success' &&
        merge.steps.some(step => step.name.startsWith('Validate resolutions') && step.conclusion === 'skipped'),
      'No candidate. Check the run summary.')
      console.log('Upstream already included. Nothing to publish.')
      return
    }
    const artifact = artifacts.artifacts.find(a => a.name === 'miles-upstream-main-candidate')
    requireTrue(artifact && !artifact.expired, 'Missing or expired candidate')
    return { id, head, artifact: artifact.name }
  }
  throw new Error('Run timed out. Check its status before dispatching again.')
}

async function publish(job, config, steps, dir) {
  const candidate = join(dir, 'sync-candidate')
  run('gh', ['run', 'download', String(job.id), '--repo', repo, '--name', job.artifact, '--dir', candidate])
  const meta = JSON.parse(readFileSync(join(candidate, 'metadata.json')))
  requireTrue(meta.base === job.head && typeof meta.has_conflicts === 'boolean' &&
    [meta.base, meta.upstream, meta.candidate].every(s => /^[0-9a-f]{40}$/.test(s)), 'Invalid candidate metadata')
  const cwd = join(dir, 'publisher')
  const clean = { HOME: dir, PATH: process.env.PATH, GIT_CONFIG_NOSYSTEM: '1', GIT_TERMINAL_PROMPT: '0' }
  run('git', ['clone', '--quiet', '--branch', 'main', '--single-branch', url, cwd], { env: clean })
  const git = (...args) => run('git', args, { env: clean, cwd })
  requireTrue(git('rev-parse', 'HEAD') === meta.base, 'Downstream moved. Start a new preview.')
  const upstream = config.env.UPSTREAM_REPOSITORY
  requireTrue(/^[\w-]+\/[\w.-]+$/.test(upstream), 'Invalid upstream repository')
  git('fetch', '--no-tags', 'https://github.com/' + upstream + '.git', 'refs/heads/main')
  requireTrue(git('rev-parse', 'FETCH_HEAD') === meta.upstream, 'Upstream moved. Start a new preview.')
  git('bundle', 'verify', join(candidate, 'candidate.bundle'))
  git('fetch', '--no-tags', join(candidate, 'candidate.bundle'), 'refs/heads/main:refs/remotes/candidate/sync')
  requireTrue(git('rev-parse', 'refs/remotes/candidate/sync') === meta.candidate &&
    git('show', '-s', '--format=%P', meta.candidate) === meta.base + ' ' + meta.upstream,
  'Candidate or parents changed')
  git('diff', '--quiet', meta.base, meta.candidate, '--', '.github/workflows')
  if (!meta.has_conflicts) {
    // Recompute the snapshot independently, allowing only workflow-directory conflicts.
    const tree = spawnSync('git', ['merge-tree', '--write-tree', '--name-only', '--no-messages', '-z',
      meta.base, meta.upstream], { cwd, env: clean, encoding: 'utf8' })
    const [oid, ...paths] = (tree.stdout || '').split('\0').filter(Boolean)
    requireTrue(tree.status === (paths.length ? 1 : 0) && /^[0-9a-f]{40}$/.test(oid) &&
      paths.every(p => p.startsWith('.github/workflows/')), 'Unexpected upstream conflicts')
    git('diff', '--quiet', oid, meta.candidate, '--', '.', ':(exclude).github/workflows')
  }
  console.log('Verified candidate', meta.candidate, 'Copilot resolutions', meta.has_conflicts)
  const permissions = { contents: 'write', issues: 'write', pull_requests: 'write' }
  await withInstallation(repo, steps.app.with['client-id'], permissions, async ({ info, token }) => {
    requireTrue(info.login === config.env.BOT_NAME && info.email === config.env.BOT_EMAIL, 'Bot mismatch')
    const summary = join(dir, 'summary')
    const output = join(dir, 'output')
    const local = { ...clean, ...config.env, GH_TOKEN: token, GH_HOST: 'github.com', GH_PROMPT_DISABLED: '1',
      GITHUB_RUN_ID: String(job.id), GITHUB_REPOSITORY: repo, GITHUB_REF: 'refs/heads/main',
      GITHUB_EVENT_NAME: 'workflow_dispatch', RUNNER_TEMP: dir, PUBLISH_REQUESTED: 'true',
      GITHUB_OUTPUT: output, GITHUB_STEP_SUMMARY: summary }
    // Run only the two local, reviewed steps matched to the dispatch SHA. Never run bundle code.
    run('bash', ['-euo', 'pipefail', '-c', steps.publish.run], { cwd, env: local })
    const values = Object.fromEntries(readFileSync(output, 'utf8').trim().split('\n').map(line => line.split('=')))
    requireTrue(/^\d+$/.test(values.pr), 'No PR number returned')
    console.log('https://github.com/' + repo + '/pull/' + values.pr)
    if (opts.merge && !meta.has_conflicts) {
      const revision = { PR: values.pr, BRANCH: values.branch, HEAD_SHA: values.head, BASE_SHA: values.base }
      run('bash', ['-euo', 'pipefail', '-c', steps['merge-pr'].run], { cwd, env: { ...local, ...revision } })
      console.log(readFileSync(summary, 'utf8').trim())
    } else console.log('Published for human review.')
  })
}

async function main() {
  requireTrue(/^[\w-]+\/[\w.-]+$/.test(repo) && !['.', '..'].includes(repo.split('/')[1]),
    'Supply --repo OWNER/REPO')
  requireTrue(!opts.merge || opts.publish, '--merge requires --publish')
  requireTrue(!opts.publish || opts.ref === 'main', 'Only main may publish')
  if (opts.key) process.env.APP_KEY_FILE = opts.key
  const { hash, config, steps } = loadWorkflow()
  requireTrue(config.jobs.publish.if.includes("github.repository == '" + repo + "'"), 'Target guard mismatch')
  if (opts.publish || process.env.APP_KEY_FILE) {
    await withInstallation(repo, steps.app.with['client-id'], { contents: 'read', pull_requests: 'read' },
      async ({ info }) => {
        requireTrue(info.login === config.env.BOT_NAME && info.email === config.env.BOT_EMAIL, 'Wrong App')
        if (opts.publish) requireTrue(['contents', 'issues', 'pull_requests'].every(p => info.granted[p] === 'write'),
          'App needs Contents, Issues and Pull requests write access')
        console.log('Local App verified', info.login)
      })
  }
  const job = await prepare(hash)
  if (!job) return
  if (!opts.publish) return console.log('Preview only. Review the candidate in Actions.')
  const dir = mkdtempSync(join(tmpdir(), 'app-upstream-sync-'))
  try { await publish(job, config, steps, dir) }
  finally { rmSync(dir, { recursive: true, force: true }) }
}

main().catch(error => {
  const safe = error.code || (error.name === 'Error' ? error.message : error.name)
  console.error(safe)
  process.exitCode = 1
})
