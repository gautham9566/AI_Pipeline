import {PlaybackTurn} from './turns.js?v=3'
const $ = selector => document.querySelector(selector)
const button = $('#toggle')
const modelSelect = $('#model-select')
let availability = null
function refreshSelection() {
  if (!socket && !starting && availability) {
    button.disabled = availability.active || (modelSelect.value === 'm3c' ? !availability.m3c : modelSelect.value === 'ensemble-v3' ? !availability.ensemble_v3 : !availability.tinyasr_auto)
  }
}
modelSelect.addEventListener('change', refreshSelection)
const interrupt = $('#interrupt')
const state = $('#state')
const tip = $('#tip')
const messages = $('#messages')
const canvas = $('canvas')
const pen = canvas.getContext('2d')
const sources = new Set()
let socket, context, mic, capture, turn, nextTime, response, starting = false
let userRow, playbackMeter
const waveform = new Float32Array(1024)
let inputLevel = 0
let lastInput = -Infinity
let intensity = 0
let phase = 0
let playbackPulse = 0
let assistantTint = 0

function measureVoice(data) {
  const samples = new Int16Array(data)
  let power = 0
  for (const sample of samples) power += sample * sample
  const rms = Math.sqrt(power / samples.length) / 32768
  // Map the full 20 ms block to a soft response from -54 to -16 dBFS.
  const level = Math.max(0, Math.min(1, (20 * Math.log10(rms + 1e-8) + 54) / 38))
  inputLevel = level * level * (3 - 2 * level)
  lastInput = performance.now()
}

function drawRing(time, level, pulse) {
  pen.clearRect(0, 0, canvas.width, canvas.height)
  for (let i = 0; i < 64; i++) {
    pen.beginPath()
    const green = 89 + i * 1.4 + 16 * level
    const sage = 100 + i * .65
    const hue = green + (sage - green) * assistantTint
    const lightness = 75 + 7 * assistantTint
    const opacity = .46 + .27 * assistantTint
    pen.strokeStyle = `hsla(${hue},95%,${lightness}%,${opacity})`
    pen.shadowColor = `hsla(${sage},100%,70%,${.35 * assistantTint})`
    pen.shadowBlur = 4 * assistantTint
    for (let j = 0; j <= 360; j += 3) {
      const a = j * Math.PI / 180
      const ripple = Math.sin(2*a - time*1.4 + i*.035)
      const radius = 133 + i*.65 + 11*pulse + level * (10 + 6*ripple)
        + (25 + 7*level)*Math.sin(3*a + i*.046 + time)
        + 12*Math.cos(5*a - time + i*.062)
        + 7*pulse*Math.sin(4*a - time*2.4 + i*.04)
        + 2*pulse*Math.sin(7*a + time*2.8 - i*.055)
      pen.lineTo(330 + Math.cos(a)*radius, 250 + Math.sin(a)*radius)
    }
    pen.stroke()
  }
}

let lastPaint = 0
function paint(ms) {
  if (ms - lastPaint < 15) {
    requestAnimationFrame(paint)
    return
  }
  const elapsed = Math.min(64, ms - lastPaint)
  lastPaint = ms
  const playing = playbackMeter && sources.size > 0
  // Hold the speaker colour through quiet syllables while ripples follow volume.
  assistantTint += ((playing ? 1 : 0) - assistantTint) * (1 - Math.exp(-elapsed / 140))
  const target = !playing && ms - lastInput < 90 ? inputLevel : 0
  let volume = 0
  if (playing) {
    playbackMeter.getFloatTimeDomainData(waveform)
    let energy = 0
    for (const sample of waveform) energy += sample * sample
    volume = Math.tanh(10 * Math.sqrt(energy / waveform.length))
  }
  const responseTime = volume > playbackPulse ? 110 : 310
  playbackPulse += (volume - playbackPulse) * (1 - Math.exp(-elapsed / responseTime))
  const timeConstant = target > intensity ? 85 : 290
  intensity += (target - intensity) * (1 - Math.exp(-elapsed / timeConstant))
  phase += elapsed / 1150 * (1 + intensity * .65)
  drawRing(phase, intensity, playbackPulse)
  requestAnimationFrame(paint)
}
requestAnimationFrame(paint)

function clearAudio() {
  for (const source of sources) {
    source.onended = null
    source.stop()
    source.disconnect()
  }
  sources.clear()
  nextTime = 0
  response = null
  interrupt.hidden = true
}
function add(role, text) {
  messages.querySelector('p')?.remove()
  const row = document.createElement('article')
  if (turn?.current) Object.assign(row.dataset, turn.current)
  const title = document.createElement('small')
  title.textContent = role
  row.append(title, document.createTextNode(text))
  messages.append(row)
  messages.scrollTop = messages.scrollHeight
  return row
}
function play({pcm, info}) {
  const buffer = context.createBuffer(1, pcm.length, 24000)
  buffer.copyToChannel(Float32Array.from(pcm, n => n / 32768), 0)
  const source = context.createBufferSource()
  source.buffer = buffer
  source.connect(playbackMeter)
  source.connect(capture, 0, 1)
  const at = Math.max(context.currentTime, nextTime || 0)
  const connection = socket
  const ack = type => {
    if (connection === socket && socket.readyState === 1) {
      const {generation, turnId, revision, index} = info
      socket.send(JSON.stringify({type, generation, turnId, revision, index}))
    }
  }
  sources.add(source)
  source.onended = () => {
    if (sources.delete(source)) {
      source.disconnect()
      ack('played')
    }
  }
  source.start(at)
  nextTime = at + buffer.duration
  setTimeout(() => {
    if (!sources.has(source)) return
    ack('playing')
    if (info.index === -1) return
    state.textContent = 'Speaking'
    if (!response?.isConnected) response = add('LOCAL VOICE', '')
    response.append(info.text + ' ')
    messages.scrollTop = messages.scrollHeight
  }, (at - context.currentTime)*1000)
}
function receive({data, target}) {
  if (target !== socket) return
  if (typeof data !== 'string') {
    const frame = turn.frame(data)
    if (frame) play(frame)
    return
  }
  const event = JSON.parse(data)
  if (event.generation != null && !turn.accept(event)) return
  if (event.state === 'Error') {
    clearAudio()
    turn.stop()
    state.textContent = 'Couldn’t respond'
    tip.textContent = event.message
    return
  }
  if (event.generation == null || event.state?.startsWith('Location') || event.state === 'ShareLocation') return
  if (event.state === 'Clear') {
    clearAudio()
    return
  }
  if (event.state === 'Confidence') {
    const labels = {verified: 'Verified', high: 'High confidence', partial: 'Partial match',
      insufficient: 'Insufficient evidence', unavailable: 'Verification unavailable'}
    tip.textContent = labels[event.level] || 'Checking sources'
    return
  }
  if (event.state === 'Sources') {
    if (state.textContent === 'Searching') state.textContent = 'Thinking'
    if (event.sources?.length && response?.isConnected) {
      const panel = add(event.exploratory ? 'MAPS & REFERENCES' : 'SOURCES', '')
      const list = document.createElement('ul')
      list.className = 'source-list'
      for (const source of event.sources) {
        try {
          const address = new URL(source.url)
          if (!['http:', 'https:'].includes(address.protocol) || address.username || address.password) continue
          const item = document.createElement('li')
          const link = document.createElement('a')
          link.href = address.href
          link.target = '_blank'
          link.rel = 'noopener noreferrer'
          link.textContent = source.title || address.hostname
          item.append(link)
          list.append(item)
        } catch { /* Ignore invalid result URLs. */ }
      }
      if (list.childElementCount) panel.append(list)
      else panel.remove()
      messages.scrollTop = messages.scrollHeight
    }
    if (['unavailable', 'no_results', 'decision_unavailable'].includes(event.search_status)) {
      tip.textContent = 'Web search is unavailable or returned no results.'
    }
    return
  }
  if (event.state === 'Speaking') {
    if (event.index === -1) state.textContent = 'Searching'
    return
  }
  if (event.state === 'Thinking') interrupt.hidden = false
  state.textContent = event.state
  if (event.partial) tip.textContent = event.partial
  if (event.state === 'Ready' && event.text) {
    // Stop any progress clip. A text-only answer has no playback receipt.
    clearAudio()
    add('LOCAL VOICE', event.text)
  } else if (event.text) {
    tip.textContent = 'You can interrupt at any time.'
    if (event.replace && userRow?.isConnected) {
      userRow.lastChild.textContent = event.text
      Object.assign(userRow.dataset, turn.current)
      messages.scrollTop = messages.scrollHeight
    } else {
      userRow = add('YOU', event.text)
    }
  }
  if (event.state === 'Ended') {
    closeSession('Conversation ended. Microphone off.')
    return
  }
  if (event.state === 'Ready') {
    interrupt.hidden = true
    tip.textContent = 'Speak to transcribe. Use End conversation to stop.'
    capture.port.onmessage = ({data}) => {
      if (socket?.readyState !== 1) return
      measureVoice(data)
      socket.send(data)
    }
  }
  if (event.message) tip.textContent = event.message
}
function closeSession(message = 'Wear headphones and allow microphone access.') {
  clearAudio()
  if (socket) {
    socket.onopen = null
    socket.onmessage = null
    socket.onclose = null
    socket.close()
    socket = null
  }
  mic?.getTracks().forEach(track => track.stop())
  if (capture) capture.port.onmessage = null
  capture?.disconnect()
  context?.close()
  playbackMeter = userRow = null
  context = capture = mic = turn = null
  starting = false
  inputLevel = 0
  button.textContent = 'Start conversation'
  modelSelect.disabled = false
  refreshSelection()
  tip.textContent = message
  state.textContent = 'Ready to talk'
}
button.onclick = async () => {
  if (socket || starting) return closeSession()
  starting = true
  modelSelect.disabled = true
  button.textContent = 'Cancel'
  state.textContent = 'Connecting'
  const attempt = turn = new PlaybackTurn()
  try {
    context = new AudioContext({sampleRate:48000, latencyHint:'interactive'})
    await context.resume()
    if (attempt !== turn) return
    playbackMeter = context.createAnalyser()
    playbackMeter.fftSize = waveform.length
    playbackMeter.connect(context.destination)
    const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1, noiseSuppression:true, echoCancellation:true, autoGainControl:false}})
    if (attempt !== turn) return stream.getTracks().forEach(track => track.stop())
    mic = stream
    await context.audioWorklet.addModule('/voice/mic.js?v=3')
    if (attempt !== turn) return
    capture = new AudioWorkletNode(context, 'capture', {numberOfInputs:2, outputChannelCount:[1]})
    context.createMediaStreamSource(mic).connect(capture)
    capture.connect(context.destination)
    const selected = new URLSearchParams({model: modelSelect.value})
    socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/voice?' + selected)
    socket.binaryType = 'arraybuffer'
    socket.onmessage = receive
    socket.onclose = () => closeSession(state.textContent === 'Couldn’t respond' ? tip.textContent : 'Session ended. Please try again.')
    button.textContent = 'End conversation'
    starting = false
  } catch {
    if (attempt === turn) closeSession('Couldn’t start. Check microphone access and try again.')
  }
}
interrupt.onclick = () => {
  if (socket?.readyState !== 1 || interrupt.hidden) return
  turn.stop()
  clearAudio()
  state.textContent = 'Stopping'
  socket.send(JSON.stringify({type:'interrupt', ...turn.current}))
}
window.addEventListener('keydown', event => {
  if (event.key === 'Escape') interrupt.click()
})
$('#clear').onclick = () => messages.replaceChildren()
window.addEventListener('pagehide', () => closeSession())
async function status() {
  let ready = false
  try {
    const result = await fetch('/health', {cache: 'no-store'})
    const data = await result.json()
    availability = data
    ready = result.ok && data.ready && !data.active && (modelSelect.value === 'm3c' ? data.m3c : modelSelect.value === 'ensemble-v3' ? data.ensemble_v3 : data.tinyasr_auto)

  } catch {

  }

  if (!socket && !starting) button.disabled = !ready
}
status()
setInterval(status, 2500)



