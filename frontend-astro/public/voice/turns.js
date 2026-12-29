// Keep JSON and PCM in the same turn, including after a local stop. A new
// socket gets a new instance. A Clear message is the only turn transition.
export class PlaybackTurn {
  current = null
  phrase = null
  stopped = false
  reply = null

  stop() {
    this.stopped = true
    this.phrase = null
  }

  accept(event) {
    const {generation, turnId, revision, state} = event
    if (!Number.isInteger(generation) || !Number.isInteger(revision) ||
        typeof turnId !== 'string' || !/^[\da-f-]{36}$/i.test(turnId)) return false
    if (!this.current || state === 'Clear' || generation > this.current.generation) {
      if (this.current && generation <= this.current.generation) return false
      this.current = {generation, turnId, revision}
      this.phrase = null
      this.stopped = false
      this.reply = null
    }
    if (this.stopped || generation !== this.current.generation ||
        turnId !== this.current.turnId || revision !== this.current.revision) return false
    // A complete text fallback ends playback for this turn only. Session
    // notifications (for example location alerts) may still arrive.
    if (this.reply === 'text' && ['Speaking', 'Sources', 'Confidence', 'Ready'].includes(state)) return false
    if (state === 'Ready' && event.text) {
      if (this.reply || typeof event.text !== 'string' || !event.text.trim()) return false
      this.phrase = null
      this.reply = 'text'
    }
    if (state === 'Speaking') {
      if (event.index >= 0) this.reply = 'audio'
      this.phrase = event
    }
    return true
  }

  frame(data) {
    const info = this.phrase
    if (!info || data.byteLength <= 28 || data.byteLength % 2) return null
    const view = new DataView(data)
    const id = info.turnId.replaceAll('-', '')
    for (let i = 0; i < 16; i++) {
      if (view.getUint8(i) !== parseInt(id.slice(2*i, 2*i+2), 16)) return null
    }
    if (view.getUint32(16) !== info.generation || view.getUint32(20) !== info.revision ||
        view.getInt32(24) !== info.index) return null
    this.phrase = null
    return {info, pcm:new Int16Array(data, 28)}
  }
}
