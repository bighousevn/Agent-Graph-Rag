const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`)
  if (!res.ok) throw new Error('Health check failed')
  return res.json()
}

export async function fetchGpuStatus() {
  const res = await fetch(`${API_BASE}/api/gpu-status`)
  if (!res.ok) throw new Error('GPU status failed')
  return res.json()
}

export async function triggerWarmup() {
  const res = await fetch(`${API_BASE}/api/warmup`, { method: 'POST' })
  return res.json()
}

export async function fetchCodes() {
  const res = await fetch(`${API_BASE}/api/codes`)
  return res.json()
}

export async function fetchLaws({ q = '', code = 'ALL', limit = 60, offset = 0 } = {}) {
  const params = new URLSearchParams({ q, code, limit: String(limit), offset: String(offset) })
  const res = await fetch(`${API_BASE}/api/laws?${params.toString()}`)
  return res.json()
}

export async function fetchLawDetail(code, entry) {
  const res = await fetch(`${API_BASE}/api/laws/${encodeURIComponent(code)}/${encodeURIComponent(entry)}`)
  if (!res.ok) throw new Error('Không tìm thấy điều luật')
  return res.json()
}

export async function fetchDemos() {
  const res = await fetch(`${API_BASE}/api/demo-questions`)
  return res.json()
}

export async function askStream({ question, mode = 'full', allowedCodes = null, signal, onEvent }) {
  const res = await fetch(`${API_BASE}/api/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      mode,
      allowed_codes: allowedCodes && allowedCodes.length > 0 ? allowedCodes : null,
    }),
    signal,
  })
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`)
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''
    for (const part of parts) {
      const line = part.trim()
      if (!line || line.startsWith(':')) continue
      if (line.startsWith('data:')) {
        const jsonStr = line.slice(5).trim()
        if (!jsonStr) continue
        try {
          onEvent(JSON.parse(jsonStr))
        } catch {
          // ignore malformed chunk
        }
      }
    }
  }
}
