// Node 20+ with no third-party packages. Keep JWTs and installation tokens in memory.
import { createPrivateKey, sign } from 'node:crypto'
import { readFileSync, realpathSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

async function request(path, token, method = 'GET', body) {
  const res = await fetch('https://api.github.com' + path, {
    method,
    redirect: 'error',
    signal: AbortSignal.timeout(20000),
    headers: {
      'User-Agent': 'github-app-upstream-sync',
      Accept: 'application/vnd.github+json',
      Authorization: 'Bearer ' + token,
      'Content-Type': 'application/json',
    },
    body: body && JSON.stringify(body),
  })
  if (!res.ok) throw new Error(method + ' ' + path + ' returned HTTP ' + res.status)
  return res.status === 204 ? null : res.json()
}

function appJWT(issuer, file) {
  let key
  try {
    key = createPrivateKey(readFileSync(file))
  } catch {
    throw new Error('Cannot read or parse the RSA key specified by APP_KEY_FILE')
  }
  if (key.asymmetricKeyType !== 'rsa') throw new Error('Expected a GitHub App RSA key')
  const now = Math.floor(Date.now() / 1000)
  const encode = obj => Buffer.from(JSON.stringify(obj)).toString('base64url')
  const data = encode({ alg: 'RS256', typ: 'JWT' }) + '.' + encode({ iss: issuer, iat: now - 60, exp: now + 240 })
  return data + '.' + sign('RSA-SHA256', Buffer.from(data), key).toString('base64url')
}

// The command-line entry point only requests read access. Trusted local adapters
// may call this function for a separately authorized one-off publication.
export async function withInstallation(repo, issuer, permissions, run) {
  if (!/^[\w-]+\/[\w.-]+$/.test(repo) || ['.', '..'].includes(repo.split('/')[1]) ||
      !/^[A-Za-z0-9]+$/.test(issuer) || !process.env.APP_KEY_FILE) {
    throw new Error('Set APP_KEY_FILE and supply OWNER/REPO and a client ID or App ID')
  }
  const [owner, name] = repo.split('/')
  const jwt = appJWT(issuer, process.env.APP_KEY_FILE)
  const app = await request('/app', jwt)
  if (![app.client_id, String(app.id)].includes(issuer)) throw new Error('App identity mismatch')
  const installation = await request('/repos/' + repo + '/installation', jwt)
  if (installation.app_id !== app.id || installation.account.login.toLowerCase() !== owner.toLowerCase()
      || installation.suspended_at) throw new Error('Wrong or suspended installation')
  const { token } = await request('/app/installations/' + installation.id + '/access_tokens', jwt, 'POST',
    { repositories: [name], permissions })
  try {
    const api = (path, method, body) => request('/repos/' + repo + path, token, method, body)
    const bot = await request('/users/' + encodeURIComponent(app.slug + '[bot]'), token)
    const metadata = await api('')
    const info = { repo, defaultBranch: metadata.default_branch, app: app.slug, appId: app.id, clientId: app.client_id,
      login: bot.login, email: bot.id + '+' + bot.login + '@users.noreply.github.com',
      granted: installation.permissions }
    return await run({ info, api, token })
  } finally {
    await request('/installation/token', token, 'DELETE')
  }
}

async function inspect([repo, issuer, number, extra]) {
  if (!repo || !issuer || extra || (number !== undefined && !/^[1-9]\d*$/.test(number))) {
    throw new Error('Usage: node verify-app.mjs OWNER/REPO CLIENT_ID [PR_NUMBER]')
  }
  const result = await withInstallation(repo, issuer, { contents: 'read', pull_requests: 'read' },
    async ({ info, api }) => {
      if (number) {
        const pr = await api('/pulls/' + number)
        info.pr = { url: pr.html_url, author: pr.user.login, base: pr.base.ref, head: pr.head.sha,
          merged: pr.merged, mergedBy: pr.merged_by?.login, commit: pr.merge_commit_sha }
        if (pr.merged) {
          const commit = await api('/git/commits/' + pr.merge_commit_sha)
          info.pr.parents = commit.parents.map(parent => parent.sha)
        }
      }
      return info
    })
  console.log(JSON.stringify(result, null, 2))
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  inspect(process.argv.slice(2)).catch(error => {
    console.error(error.message)
    process.exitCode = 1
  })
}
