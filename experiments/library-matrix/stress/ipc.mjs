export function invoke(child, round) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(Error('Worker timeout')), 120000)
    const exit = (code, signal) => finish(Error('Worker exited ' + (signal ?? code)))
    const done = value => finish(null, value)
    function finish(error, value) {
      clearTimeout(timer)
      child.off('message', done).off('exit', exit).off('error', finish)
      if (error) reject(error)
      else resolve(value)
    }
    child.once('message', done).once('exit', exit).once('error', finish)
    child.send(round)
  })
}
