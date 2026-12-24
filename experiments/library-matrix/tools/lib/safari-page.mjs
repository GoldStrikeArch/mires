// The outer page is never measured. Use the same page-realm bootstrap as WebDriver.
const endpoint = location.pathname
const post = payload => fetch(endpoint + '/result', { method: 'POST', body: JSON.stringify(payload) })
async function run(text, { token, load, bootstrap }) {
  const frame = document.createElement('iframe')
  const prefix = '/__load/' + load
  frame.src = prefix + '/library-matrix.html?load=' + load
  const loaded = new Promise(resolve => { frame.onload = resolve })
  document.body.appendChild(frame)
  try {
    await loaded
    const doc = frame.contentDocument
    let hidden = doc.hidden
    doc.addEventListener('visibilitychange', () => { hidden ||= doc.hidden })
    const cspViolations = []
    doc.addEventListener('securitypolicyviolation', e => cspViolations.push({ directive: e.effectiveDirective, blocked: e.blockedURI }))
    const result = await new Promise((resolve, reject) => {
      doc.addEventListener('library-matrix-result', event => {
        const message = JSON.parse(event.detail)
        if (message.token === token) resolve(message.result)
      })
      const script = doc.createElement('script')
      script.type = 'module'
      // Preserve the JSON text of config (including negative zero).
      script.dataset.libraryMatrix = text.replace(/}$/, ',"heartbeatUrl":"/__heartbeat?load=' + load + '"}')
      script.onerror = () => reject(Error('Safari bootstrap failed'))
      script.src = prefix + bootstrap
      doc.head.append(script)
    })
    await new Promise(resolve => setTimeout(resolve, 250))
    return { ...result, cspViolations, hidden: hidden || doc.hidden }
  } finally { frame.remove() }
}
await post({ ready: true, userAgent: navigator.userAgent, platform: navigator.platform })
for (;;) {
  const response = await fetch(endpoint + '/next')
  if (!response.ok) break
  const text = await response.text()
  const command = JSON.parse(text)
  if (command.done) break
  let result
  try { result = await run(text, command) }
  catch (error) { result = { status: 'error', error: { message: error.message } } }
  await post({ token: command.token, result })
}
document.body.textContent = 'Safari benchmark session finished. You can close this tab.'
