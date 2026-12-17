// Firefox imports from executeAsyncScript run in Marionette's sandbox. In particular,
// reading TextEncoder output there can cross a compartment boundary on every byte.
export async function runInPage(driver, operation, ...args) {
  const source = `
    const script = document.querySelector('script[data-experiment]')
    const args = JSON.parse(script.dataset.experiment)
    script.remove()
    const dispatch = document.dispatchEvent.bind(document)
    const Event = CustomEvent
    const encode = JSON.stringify
    try {
      if (globalThis !== window || !(new TextEncoder().encode('') instanceof Uint8Array)) {
        throw Error('Expected native page objects')
      }
      const value = await (${operation})(...args)
      dispatch(new Event('experiment-result', { detail: encode({ value }) }))
    } catch (error) {
      dispatch(new Event('experiment-result', { detail: encode({ error: String(error) }) }))
    }
  `
  const json = await driver.executeAsyncScript(`
    const done = arguments[2]
    document.addEventListener('experiment-result', event => done(event.detail), { once: true })
    const script = document.createElement('script')
    script.type = 'module'
    script.dataset.experiment = arguments[1]
    script.textContent = arguments[0]
    document.head.append(script)
  `, source, JSON.stringify(args))
  const result = JSON.parse(json)
  if (result.error) throw Error(result.error)
  return result.value
}
