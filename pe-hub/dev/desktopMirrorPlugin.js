import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import readline from 'node:readline'
import { spawn } from 'node:child_process'

const SCRIPT_MARKER = path.join(
  'scripts',
  'experiments',
  'scratch-benchmark',
  '01_tune_matrix.sh',
)

function appDataDir() {
  const override = process.env.PE_HUB_APP_DATA_DIR?.trim()
  if (override) return override
  const home = os.homedir()
  if (process.platform === 'darwin') {
    return path.join(home, 'Library', 'Application Support', 'pe-hub')
  }
  if (process.platform === 'win32') {
    return path.join(process.env.LOCALAPPDATA || home, 'pe-hub')
  }
  return path.join(home, '.local', 'share', 'pe-hub')
}

function readStorage(appData) {
  try {
    return JSON.parse(fs.readFileSync(path.join(appData, 'desktop_settings.json'), 'utf8'))
  } catch {
    return {}
  }
}

function nonEmpty(value, fallback) {
  return typeof value === 'string' && value.trim() ? value.trim() : fallback
}

function findScriptsRoot(start) {
  let dir = path.resolve(start)
  for (let i = 0; i < 8; i += 1) {
    if (fs.existsSync(path.join(dir, SCRIPT_MARKER))) return dir
    const parent = path.dirname(dir)
    if (parent === dir) return null
    dir = parent
  }
  return null
}

function envPython(envDir) {
  return process.platform === 'win32'
    ? path.join(envDir, 'python.exe')
    : path.join(envDir, 'bin', 'python')
}

function envBinDir(envDir) {
  return process.platform === 'win32' ? path.join(envDir, 'Scripts') : path.join(envDir, 'bin')
}

function which(name) {
  const pathVar = process.env.PATH || ''
  for (const dir of pathVar.split(path.delimiter)) {
    if (!dir) continue
    const candidate = path.join(dir, name)
    try {
      if (fs.statSync(candidate).isFile()) return candidate
    } catch {
      // keep looking
    }
  }
  return null
}

function readMarker(envDir) {
  try {
    return JSON.parse(fs.readFileSync(path.join(envDir, '.pe_hub_bootstrap.json'), 'utf8'))
  } catch {
    return null
  }
}

function appVersion() {
  try {
    const conf = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), 'src-tauri/tauri.conf.json'), 'utf8'),
    )
    return typeof conf.version === 'string' ? conf.version : '0.2.0'
  } catch {
    return '0.2.0'
  }
}

function platformName() {
  if (process.platform === 'win32') return 'windows'
  if (process.platform === 'darwin') return 'macos'
  return process.platform
}

function resolveLayout() {
  const appData = appDataDir()
  const stored = readStorage(appData)
  const envDir = path.join(appData, 'env')
  const marker = readMarker(envDir)
  const desktopPython = envPython(envDir)
  const desktopReady = fs.existsSync(desktopPython) && marker !== null
  const fallbackPython = which('python3') || which('python')
  return {
    appData,
    envDir,
    dataDir: nonEmpty(stored.dataDir, path.join(appData, 'datasets')),
    weightsDir: nonEmpty(stored.weightsDir, path.join(appData, 'weights')),
    experimentsDir: nonEmpty(stored.experimentsDir, path.join(appData, 'experiments')),
    vendorModelsDir: path.join(appData, 'vendor', 'models'),
    envBin: envBinDir(envDir),
    python: desktopReady ? desktopPython : fallbackPython,
    envReady: Boolean(desktopReady || fallbackPython),
    marker,
    scriptsRoot: findScriptsRoot(process.cwd()),
  }
}

function publicStatus(layout) {
  const warnings = Array.isArray(layout.marker?.warnings) ? layout.marker.warnings : []
  return {
    appVersion: appVersion(),
    platform: platformName(),
    appDataDir: layout.appData,
    dataDir: layout.dataDir,
    weightsDir: layout.weightsDir,
    experimentsDir: layout.experimentsDir,
    envReady: layout.envReady,
    hasViennarna: Boolean(layout.marker?.has_viennarna),
    hasOptiprime: Boolean(layout.marker?.has_optiprime),
    bootstrapWarnings: warnings,
    installedAssets: [],
    backendUrls: null,
    cli: {
      installed: false,
      binDir: path.join(layout.appData, 'bin'),
      commands: [],
      note: null,
    },
    scriptsRoot: layout.scriptsRoot,
  }
}

function validSlug(slug) {
  return (
    typeof slug === 'string' &&
    slug.length > 0 &&
    slug.length <= 80 &&
    /^[A-Za-z0-9._-]+$/.test(slug) &&
    !slug.startsWith('.')
  )
}

function findBash() {
  return which('bash') || (fs.existsSync('/bin/bash') ? '/bin/bash' : null)
}

function sameDir(left, right) {
  try {
    if (fs.existsSync(left) && fs.existsSync(right)) {
      return fs.realpathSync(left) === fs.realpathSync(right)
    }
  } catch {
    // fall through
  }
  return path.resolve(left) === path.resolve(right)
}

function copyTree(src, dst) {
  if (!fs.existsSync(src) || !fs.statSync(src).isDirectory()) return
  if (sameDir(src, dst)) return
  const srcReal = fs.realpathSync(src)
  if (fs.existsSync(dst)) {
    const dstReal = fs.realpathSync(dst)
    if (dstReal.startsWith(srcReal + path.sep)) {
      throw new Error(`Cannot copy ${src} into its own subdirectory ${dst}`)
    }
  }
  fs.cpSync(src, dst, { recursive: true, force: false, errorOnExist: false })
}

function collectBenchmarkFiles(dir, depth, out) {
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory() || depth > 2) return
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const filePath = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      collectBenchmarkFiles(filePath, depth + 1, out)
      continue
    }
    if (!entry.isFile()) continue
    const kind = entry.name.endsWith('.json')
      ? 'json'
      : entry.name === 'summary.csv' || entry.name.endsWith('.csv')
        ? 'csv'
        : null
    if (!kind) continue
    let content = ''
    try {
      content = fs.readFileSync(filePath, 'utf8')
    } catch {
      continue
    }
    const parent = path.basename(path.dirname(filePath))
    const stem = entry.name.replace(/\.[^.]+$/, '')
    out.push({
      id: `synced-${filePath}`,
      name: depth > 0 ? `${parent}/${stem}` : stem,
      path: filePath,
      kind,
      content,
    })
  }
}

function openDirectory(dir) {
  fs.mkdirSync(dir, { recursive: true })
  if (!process.env.DISPLAY && !process.env.WAYLAND_DISPLAY) return
  const opener =
    process.platform === 'darwin' ? 'open' : process.platform === 'win32' ? 'explorer' : 'xdg-open'
  const child = spawn(opener, [dir], { detached: true, stdio: 'ignore' })
  child.unref()
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    req.on('data', (chunk) => chunks.push(chunk))
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8')
      if (!raw.trim()) {
        resolve({})
        return
      }
      try {
        resolve(JSON.parse(raw))
      } catch {
        reject(new Error('Request body must be JSON.'))
      }
    })
    req.on('error', reject)
  })
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload ?? {})
  res.statusCode = status
  res.setHeader('content-type', 'application/json')
  res.end(body)
}

export function desktopMirrorPlugin() {
  /** @type {Map<string, import('node:child_process').ChildProcess>} */
  const jobs = new Map()
  /** @type {Set<import('node:http').ServerResponse>} */
  const subscribers = new Set()

  const emit = (event) => {
    const chunk = `data: ${JSON.stringify(event)}\n\n`
    for (const subscriber of subscribers) {
      subscriber.write(chunk)
    }
  }

  const startRun = (slug, script) => {
    if (!validSlug(slug)) {
      throw new Error(
        'Run name must be a short slug made of letters, numbers, dots, underscores, or hyphens.',
      )
    }
    if (typeof script !== 'string' || !script.trim()) {
      throw new Error('The run script is empty.')
    }
    const layout = resolveLayout()
    if (!layout.python) {
      throw new Error(
        'The desktop Python environment is not ready. Finish setup, then start the run from this app.',
      )
    }
    const bash = findBash()
    if (!bash) {
      throw new Error(
        'bash was not found. Copy the script and run it from a shell that has bash. Results belong in the experiments folder shown above.',
      )
    }

    const outputDir = path.join(layout.experimentsDir, slug)
    fs.mkdirSync(outputDir, { recursive: true })
    const scriptPath = path.join(outputDir, 'run.sh')
    fs.writeFileSync(scriptPath, script.replace(/\r\n/g, '\n'))
    fs.chmodSync(scriptPath, 0o755)

    const pathValue = fs.existsSync(layout.envBin)
      ? `${layout.envBin}${path.delimiter}${process.env.PATH || ''}`
      : process.env.PATH || ''

    const child = spawn(bash, [scriptPath], {
      cwd: outputDir,
      env: {
        ...process.env,
        PE_PROJECT_ROOT: layout.appData,
        DATA_ROOT: layout.dataDir,
        MODEL_ROOT: layout.vendorModelsDir,
        WEIGHTS_ROOT: layout.weightsDir,
        EXPERIMENTS_ROOT: layout.experimentsDir,
        PLUGINS_ROOT: path.join(layout.appData, 'plugins'),
        VENDOR_PLUGINS_ROOT: path.join(layout.appData, 'vendor', 'plugins'),
        PYTHON: layout.python,
        PATH: pathValue,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
    })

    const id = `${slug}-${child.pid}`
    jobs.set(id, child)

    const pipe = (stream) => {
      if (!stream) return
      const lines = readline.createInterface({ input: stream })
      lines.on('line', (line) => {
        emit({ id, kind: 'log', line, code: null })
      })
    }
    pipe(child.stdout)
    pipe(child.stderr)

    child.on('error', (error) => {
      emit({ id, kind: 'log', line: error.message, code: null })
      if (!jobs.has(id)) return
      jobs.delete(id)
      emit({ id, kind: 'exit', line: null, code: 1 })
    })
    child.on('exit', (code) => {
      if (!jobs.has(id)) return
      jobs.delete(id)
      emit({ id, kind: 'exit', line: null, code: code ?? 1 })
    })

    return {
      id,
      outputDir,
      scriptPath,
    }
  }

  const stopRun = (id) => {
    const child = jobs.get(id)
    if (!child || child.pid == null) {
      throw new Error(`No local run with id ${id}`)
    }
    if (process.platform !== 'win32') {
      try {
        process.kill(-child.pid, 'SIGTERM')
      } catch {
        try {
          child.kill('SIGTERM')
        } catch {
          // The exit handler reports the result.
        }
      }
      return
    }
    child.kill()
  }

  const updateStorage = (body) => {
    const dataDir = typeof body.dataDir === 'string' ? body.dataDir.trim() : ''
    const weightsDir = typeof body.weightsDir === 'string' ? body.weightsDir.trim() : ''
    const experimentsDir = typeof body.experimentsDir === 'string' ? body.experimentsDir.trim() : ''
    if (!dataDir || !weightsDir || !experimentsDir) {
      throw new Error('Data, weights, and experiments directories cannot be empty.')
    }
    const previous = resolveLayout()
    fs.mkdirSync(previous.appData, { recursive: true })
    fs.writeFileSync(
      path.join(previous.appData, 'desktop_settings.json'),
      JSON.stringify({ dataDir, weightsDir, experimentsDir }, null, 2),
    )
    fs.mkdirSync(dataDir, { recursive: true })
    fs.mkdirSync(weightsDir, { recursive: true })
    fs.mkdirSync(experimentsDir, { recursive: true })
    if (body.copyExisting !== false) {
      copyTree(previous.dataDir, dataDir)
      copyTree(previous.weightsDir, weightsDir)
      copyTree(previous.experimentsDir, experimentsDir)
    }
    return publicStatus(resolveLayout())
  }

  return {
    name: 'pe-hub-desktop-mirror',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = (req.url || '').split('?')[0]
        if (!url.startsWith('/__pe_hub/desktop')) {
          next()
          return
        }

        const finish = (status, payload) => sendJson(res, status, payload)
        const run = async () => {
          if (req.method === 'GET' && url === '/__pe_hub/desktop/status') {
            finish(200, publicStatus(resolveLayout()))
            return
          }
          if (req.method === 'GET' && url === '/__pe_hub/desktop/benchmarks') {
            const files = []
            collectBenchmarkFiles(resolveLayout().experimentsDir, 0, files)
            files.sort((a, b) => a.name.localeCompare(b.name))
            finish(200, files)
            return
          }
          if (req.method === 'GET' && url === '/__pe_hub/desktop/runs/events') {
            res.writeHead(200, {
              'content-type': 'text/event-stream',
              'cache-control': 'no-cache',
              connection: 'keep-alive',
            })
            res.write(': ok\n\n')
            subscribers.add(res)
            req.on('close', () => subscribers.delete(res))
            return
          }
          if (req.method === 'POST' && url === '/__pe_hub/desktop/runs') {
            const body = await readBody(req)
            finish(200, startRun(body.slug, body.script))
            return
          }
          if (req.method === 'POST' && url === '/__pe_hub/desktop/runs/stop') {
            const body = await readBody(req)
            stopRun(body.id)
            finish(200, {})
            return
          }
          if (req.method === 'POST' && url === '/__pe_hub/desktop/storage') {
            const body = await readBody(req)
            finish(200, updateStorage(body))
            return
          }
          if (req.method === 'POST' && url === '/__pe_hub/desktop/open-experiments') {
            openDirectory(resolveLayout().experimentsDir)
            finish(200, {})
            return
          }
          if (req.method === 'POST' && url === '/__pe_hub/desktop/open-app-data') {
            openDirectory(resolveLayout().appData)
            finish(200, {})
            return
          }
          finish(404, { error: `Unknown desktop mirror route ${url}` })
        }

        Promise.resolve(run()).catch((error) => {
          if (res.headersSent) return
          finish(400, { error: error instanceof Error ? error.message : String(error) })
        })
      })
    },
  }
}
