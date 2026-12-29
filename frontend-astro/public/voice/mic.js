// Compare 20 ms blocks at 6 kHz against the preceding half second of playback.
// Only the microphone channel is sent to the server. The worklet output stays silent.
const FRAME = 960
const STEP = 8
const SIZE = FRAME / STEP
const HISTORY = 26 * SIZE

class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.block = new Int16Array(FRAME)
    this.reference = new Float32Array(HISTORY)
    this.mic = new Float32Array(SIZE)
    this.offset = 0
    this.tail = 0
  }

  isEcho() {
    let energy = 0
    let referenceEnergy = 0
    for (let i = 0; i < SIZE; i++) {
      energy += this.mic[i] ** 2
      referenceEnergy += this.reference[i] ** 2
    }
    if (energy < 1e-9) return true
    for (let start = 0; start <= HISTORY - SIZE; start++) {
      if (start) {
        referenceEnergy += this.reference[start + SIZE - 1] ** 2 - this.reference[start - 1] ** 2
      }
      if (referenceEnergy < 1e-9) continue
      let dot = 0
      for (let i = 0; i < SIZE; i++) dot += this.mic[i] * this.reference[start + i]
      // Normalized correlation is independent of the speaker volume.
      if (dot * dot > 0.48 ** 2 * energy * referenceEnergy) return true
    }
    return false
  }

  process(inputs) {
    const input = inputs[0]?.[0]
    const playback = inputs[1]?.[0]
    if (!input) return true
    if (playback) this.tail = 26
    for (let i = 0; i < input.length; i++) {
      const index = Math.floor(this.offset / STEP)
      this.mic[index] += input[i]
      this.reference[HISTORY - SIZE + index] += playback?.[i] || 0
      this.block[this.offset++] = Math.max(-1, Math.min(1, input[i])) * 32767
      if (this.offset === FRAME) {
        if (this.tail > 0) {
          if (this.isEcho()) this.block.fill(0)
          this.tail--
        }
        this.port.postMessage(this.block.buffer, [this.block.buffer])
        this.block = new Int16Array(FRAME)
        this.reference.copyWithin(0, SIZE)
        this.reference.fill(0, HISTORY - SIZE)
        this.mic.fill(0)
        this.offset = 0
      }
    }
    return true
  }
}
registerProcessor('capture', Capture)
