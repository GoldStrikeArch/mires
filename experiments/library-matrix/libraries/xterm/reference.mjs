// The pinned xterm.js core terminal, driven synchronously.
import { CoreTerminal } from '../../node_modules/@xterm/headless/matrix-entry.mjs'
import { program } from './program.mjs'

// Buffers schedule a timer after a resize to shrink their arrays once the page is idle. A
// synchronous run ends before it fires, so the timers are left out here and in every port.
const idle = { clear() {}, enqueue() {} }
const leaveOutTimers = ({ activeBuffer, inactiveBuffer }) => {
  activeBuffer._memoryCleanupQueue = inactiveBuffer._memoryCleanupQueue = idle
}

export const open = (options) => {
  const terminal = new CoreTerminal(options)
  const { buffers } = terminal._bufferService
  leaveOutTimers({ activeBuffer: buffers.normal, inactiveBuffer: buffers.alt })
  buffers.onBufferActivate(leaveOutTimers)
  return terminal
}

export const run = program(open)
