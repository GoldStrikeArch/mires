// The same terminal without its event plumbing, which the ports do not reproduce: the internal
// notifications with one fixed listener are direct calls, and the three list events that every
// marker listens to are one loop over the markers of the buffer. Everything else is the npm code.
import { program } from './program.mjs'
import { open } from './reference.mjs'

class Marker {
  isDisposed = false
  listeners = []

  constructor(line) {
    this.line = line
  }

  onDispose(listener) {
    this.listeners.push(listener)
  }

  dispose() {
    if (this.isDisposed) return
    this.isDisposed = true
    this.line = -1
    for (const listener of this.listeners) listener()
  }
}

// Disposing a marker removes it from the list, so the loops run backwards.
function watch(lines, markers) {
  lines.onTrimEmitter.fire = (amount) => {
    for (let i = markers.length - 1; i >= 0; i--) {
      const marker = markers[i]
      marker.line -= amount
      if (marker.line < 0) marker.dispose()
    }
  }
  lines.onInsertEmitter.fire = ({ index, amount }) => {
    for (const marker of markers) if (marker.line >= index) marker.line += amount
  }
  lines.onDeleteEmitter.fire = ({ index, amount }) => {
    for (let i = markers.length - 1; i >= 0; i--) {
      const marker = markers[i]
      if (marker.line >= index && marker.line < index + amount) marker.dispose()
      if (marker.line > index) marker.line -= amount
    }
  }
}

function addMarker(y) {
  if (this.watched !== this.lines) {
    this.watched = this.lines
    watch(this.lines, this.markers)
  }
  const marker = new Marker(y)
  this.markers.push(marker)
  marker.onDispose(() => this._removeMarker(marker))
  return marker
}

const silent = () => {}

export const run = program((options) => {
  const terminal = open(options)
  const { _bufferService: service, _inputHandler: handler } = terminal
  const own = ({ activeBuffer, inactiveBuffer }) => {
    activeBuffer.addMarker = inactiveBuffer.addMarker = addMarker
  }
  own({ activeBuffer: service.buffers.normal, inactiveBuffer: service.buffers.alt })
  service.buffers.onBufferActivate(own)
  handler._onLineFeed.fire = handler._onCursorMove.fire = silent
  service._onScroll.fire = () => {
    const { active } = service.buffers
    handler.markRangeDirty(active.scrollTop, active.scrollBottom)
  }
  return terminal
})
