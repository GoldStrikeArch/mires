// A local, opt-in transport for a real Safari installation without WebDriver enabled.
// Only the new tab talks to this loopback server. Each load gets a new document and
// module map. Never change Safari preferences or interact with an existing tab.
import { randomUUID } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { stringifyPreservingNegZero } from './canonical.mjs'

export function safariTransport() {
  let handle
  return {
    route: (url, req, res) => handle?.(url, req, res) ?? false,
    async open(origin, bootstrap) {
      if (process.platform !== 'darwin') return { error: 'The local Safari runner requires macOS' }
      if (handle) throw Error('Only one Safari tab per server')
      const path = '/__safari/' + randomUUID()
      const page = readFileSync(new URL('safari-page.mjs', import.meta.url))
      const ready = Promise.withResolvers()
      let pending, send, timer, stopped = false
      function next() {
        if (!send || (!pending && !stopped)) return
        send.end(stringifyPreservingNegZero(stopped ? { done: true } : pending.command))
        send = null
      }
      handle = (url, req, res) => {
        if (!url.pathname.startsWith(path)) return false
        res.setHeader('cache-control', 'no-store')
        res.setHeader('cross-origin-opener-policy', 'same-origin')
        res.setHeader('cross-origin-embedder-policy', 'require-corp')
        res.setHeader('content-security-policy', "default-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        if (url.pathname === path) {
          res.setHeader('content-type', 'text/html; charset=utf-8')
          res.end(`<!doctype html><title>Safari · library matrix</title><style>body{font:16px system-ui} iframe{position:fixed;inset:0;width:100%;height:100%;border:none}</style><body>Preparing the Safari benchmark…<script type="module" src="${path}/client"></script>`)
        } else if (url.pathname === path + '/client') {
          res.setHeader('content-type', 'text/javascript; charset=utf-8')
          res.end(page)
        } else if (url.pathname === path + '/next') {
          send?.writeHead(409).end()
          send = res
          res.on('close', () => { if (send === res) send = null })
          next()
        } else if (req.method === 'POST' && req.headers.origin === origin && url.pathname === path + '/result') {
          let body = ''
          req.setEncoding('utf8')
          req.on('data', part => { body += part })
          req.on('end', () => {
            try {
              const message = JSON.parse(body)
              if (message.ready) ready.resolve(message)
              else if (pending && message.token === pending.command.token) {
                pending.resolve(message.result)
                pending = null
              } else throw Error('Unexpected response')
              res.writeHead(204).end()
            } catch (error) { res.writeHead(400).end(error.message) }
          })
        } else res.writeHead(404).end()
        return true
      }
      const driver = {
        async runLocal(load, moduleUrl, exportName, config) {
          if (pending || stopped) throw Error('Invalid Safari runner state')
          const waiter = Promise.withResolvers()
          pending = { ...waiter, command: { token: randomUUID(), load, bootstrap, moduleUrl, exportName, config } }
          next()
          return waiter.promise
        },
        async quit() {
          if (stopped) return
          stopped = true
          pending?.reject(Error('Safari session closed'))
          next()
          // The controller polls once more after posting its last response.
          await new Promise(resolve => setTimeout(resolve, 300))
          handle = null
        },
      }
      try {
        timer = setTimeout(() => ready.reject(Error('No response from the Safari benchmark tab')), 30000)
        execFileSync('/usr/bin/open', ['-a', 'Safari', origin + path])
        const { userAgent, platform } = await ready.promise
        const version = /Version\/([\d.]+).* Safari\//.exec(userAgent)?.[1]
        if (!version) throw Error('Unexpected Safari user agent ' + userAgent)
        return { name: 'safari', driver, environment: { name: 'safari', version, label: 'Safari ' + version,
          userAgent, platform, headless: false, driver: 'loopback page, fresh frame per cell' } }
      } catch (error) {
        await driver.quit()
        return { error: error.message }
      } finally { clearTimeout(timer) }
    },
  }
}
