import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowUp,
  BarChart3,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  Download,
  FileText,
  HelpCircle,
  Info,
  Loader2,
  Menu,
  MessageSquare,
  Moon,
  Plus,
  RefreshCw,
  Scale,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Sun,
  Trash2,
  X,
  Zap,
} from 'lucide-react'
import {
  askStream,
  fetchCodes,
  fetchDemos,
  fetchGpuStatus,
  fetchHealth,
  fetchLawDetail,
  fetchLaws,
  triggerWarmup,
} from './api.js'

const STORAGE_KEY = 'legalai_threads_v4'

const DEFAULT_STEPS = [
  { id: 'dien_dat_lai', label: 'Bước 1 · Chuẩn hóa câu hỏi sang ngôn ngữ pháp lý' },
  { id: 'tim_dieu', label: 'Bước 2 · Tìm điều luật từ 4 hướng (Vòng 1)' },
  { id: 'tham_dinh', label: 'Bước 3 · Sàng lọc điều kiện từng điều' },
  { id: 'hop2', label: 'Bước 4 · Rà soát lỗ hổng & mở rộng trên đồ thị (Vòng 2)' },
  { id: 'symbolic', label: 'Bước 5 · Suy luận ký hiệu theo luật phần chung & lộ trình chứng minh' },
  { id: 'tra_loi', label: 'Bước 6 · Suy luận theo chuẩn luật sư (IRAC) & viết câu trả lời' },
  { id: 'cove', label: 'Bước 7 · Hậu kiểm 2 tầng & kiểm chứng độc lập (CoVe)' },
]

function formatStepDetail(stepId, info) {
  if (!info) return ''
  if (stepId === 'dien_dat_lai') return info.text ? `“${info.text}”` : 'Giữ nguyên câu hỏi gốc'
  if (stepId === 'tim_dieu') {
    const list = info.ung_vien || []
    return `Tìm được ${list.length} điều ứng viên: ${list.slice(0, 5).join(', ')}${list.length > 5 ? '…' : ''}`
  }
  if (stepId === 'tham_dinh') {
    return `Đang/đã sàng lọc ${info.xong || 0}/${info.tong || 0} điều (${info.dieu || ''}: ${info.ap_dung ? 'phù hợp' : 'loại mềm'})`
  }
  if (stepId === 'hop2') {
    const added = info.added || []
    return added.length > 0 ? `Kéo thêm ${added.length} điều: ${added.join(', ')}` : 'Đủ căn cứ — không cần bổ sung thêm'
  }
  if (stepId === 'symbolic') {
    const facts = info.facts || []
    if (typeof info.steps === 'number') {
      return info.steps > 0 ? `Áp dụng ${info.steps} quy tắc từ ${facts.length} dữ kiện${(info.missing || []).length ? ` · cần hỏi thêm ${(info.missing || []).length} dữ kiện` : ''}` : 'Không có quy tắc phần chung nào áp dụng được'
    }
    return facts.length > 0 ? facts.slice(0, 2).join(' · ') : 'Không phát hiện mốc số liệu/thời hạn đặc biệt'
  }
  if (stepId === 'tra_loi') return `Tổng hợp từ ${info.so_dieu || 0} điều luật đã chọn theo cấu trúc IRAC`
  if (stepId === 'cove') {
    if (info.status === 'running') return 'Đang kiểm tra trích dẫn & quy tắc cứng...'
    if (info.revised) return `Đã kiểm chứng & tự sửa bản nháp (${info.n_questions || 0} câu hỏi CoVe)`
    if (info.triggered) return `Đã đối chiếu độc lập CoVe (${info.n_questions || 0} câu hỏi) — không mâu thuẫn`
    return 'Hậu kiểm Tầng 1 đạt chuẩn — trích dẫn và quy tắc hợp lệ'
  }
  return ''
}

function ReasoningTimeline({ steps, activeStep, streaming, totalSeconds }) {
  const [open, setOpen] = useState(true)
  const doneCount = steps.filter((s) => s.status === 'done').length

  return (
    <div className="timeline-card">
      <div className="timeline-header" onClick={() => setOpen((v) => !v)}>
        <div className="timeline-header-left">
          {streaming ? (
            <Loader2 size={15} className="spin" style={{ color: 'var(--brand)' }} />
          ) : (
            <CheckCircle2 size={15} style={{ color: 'var(--green)' }} />
          )}
          <span>
            {streaming
              ? `Đang suy luận pháp lý (${doneCount}/${steps.length} bước)…`
              : `Hoàn tất ${doneCount}/${steps.length} bước suy luận${totalSeconds ? ` trong ${totalSeconds.toFixed(1)}s` : ''}`}
          </span>
        </div>
        {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
      </div>
      {open && (
        <div className="timeline-steps">
          {steps.map((s) => {
            const isRunning = streaming && activeStep === s.id && s.status !== 'done'
            const dotClass = s.status === 'done' ? 'done' : isRunning ? 'running' : 'pending'
            return (
              <div className="step-row" key={s.id}>
                <div className={`step-dot ${dotClass}`}>
                  {s.status === 'done' ? (
                    <Check size={11} strokeWidth={3} />
                  ) : isRunning ? (
                    <Loader2 size={11} className="spin" />
                  ) : (
                    <span style={{ width: 5, height: 5, borderRadius: 99, background: 'currentColor' }} />
                  )}
                </div>
                <div className="step-content">
                  <div className="step-label-row">
                    <span className={`step-label ${dotClass === 'pending' ? 'pending' : ''}`}>{s.label}</span>
                    {s.elapsedMs != null && <span className="step-ms">{(s.elapsedMs / 1000).toFixed(2)}s</span>}
                  </div>
                  {s.detail && <div className="step-detail">{s.detail}</div>}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

function FocusLawModal({ open, onClose, documents, selectedCodes, onApply }) {
  const [q, setQ] = useState('')
  const [draft, setDraft] = useState(selectedCodes)

  useEffect(() => {
    if (open) setDraft(selectedCodes)
  }, [open, selectedCodes])

  if (!open) return null

  const filtered = documents.filter((d) =>
    `${d.code} ${d.name} ${d.so_hieu}`.toLowerCase().includes(q.trim().toLowerCase()),
  )

  const toggle = (code) => {
    setDraft((prev) => (prev.includes(code) ? prev.filter((c) => c !== code) : [...prev, code]))
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 15 }}>
            <Scale size={18} style={{ color: 'var(--brand)' }} />
            <span>Chọn luật áp dụng ({draft.length}/{documents.length})</span>
          </div>
          <button className="icon-btn" onClick={onClose}><X size={17} /></button>
        </div>
        <div className="modal-body">
          <div className="search-box">
            <Search size={15} style={{ color: 'var(--text-faint)' }} />
            <input
              placeholder="Tìm theo tên hoặc số hiệu văn bản (vd: BLHS, 91/2015, 250/2025)..."
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Để trống để AI tự động tra cứu trên toàn bộ kho 23 văn bản pháp lý (9 văn bản quy phạm · 2.136 điều luật &amp; 14 hướng dẫn TANDTC).
          </div>
          {filtered.map((doc) => {
            const checked = draft.includes(doc.code)
            return (
              <label key={doc.code} className="check-row">
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggle(doc.code)}
                  style={{ marginTop: 3, accentColor: 'var(--brand)' }}
                />
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 600, fontSize: 13.5 }}>{doc.name}</div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 2 }}>
                    {doc.so_hieu} · {doc.article_count} điều · <span style={{ color: 'var(--green)' }}>{doc.status}</span>
                  </div>
                </div>
              </label>
            )
          })}
        </div>
        <div className="modal-foot">
          <button className="ghost-btn" onClick={() => setDraft([])}>Bỏ chọn tất cả</button>
          <button className="ghost-btn" onClick={onClose}>Hủy</button>
          <button
            className="primary-btn"
            onClick={() => {
              onApply(draft)
              onClose()
            }}
          >
            Áp dụng
          </button>
        </div>
      </div>
    </div>
  )
}

function ProofNode({ node, depth = 0 }) {
  const isFact = node.loai === 'du_kien'
  const color = isFact ? 'var(--muted, #667)' : node.trang_thai === 'đã chứng minh' ? 'var(--green)' : '#b7791f'
  return (
    <div style={{ marginLeft: depth ? 16 : 0, borderLeft: depth ? '2px solid #e2e8f0' : 'none', paddingLeft: depth ? 8 : 0, marginTop: 4 }}>
      <div style={{ fontSize: 12.5 }}>
        <span style={{ fontWeight: 700, color }}>[{node.id}]</span>{' '}
        {isFact ? (
          <span>{node.noi_dung}{node.trich ? <em style={{ color: '#667' }}> — “{node.trich}”</em> : null}</span>
        ) : (
          <span>
            <strong>{node.quy_tac}</strong> ({node.can_cu}): {node.noi_dung}{' '}
            <span style={{ color, fontSize: 11 }}>[{node.trang_thai}]</span>
          </span>
        )}
      </div>
      {(node.con || []).map((c, i) => <ProofNode key={i} node={c} depth={depth + 1} />)}
    </div>
  )
}

function ProofRoadmap({ proof }) {
  const tree = proof.lo_trinh || {}
  return (
    <div className="irac-box">
      <div style={{ fontWeight: 700, fontSize: 12, color: 'var(--green)' }}>LỘ TRÌNH CHỨNG MINH (BỘ MÁY SUY LUẬN KÝ HIỆU)</div>
      {(tree.goc || []).map((n, i) => <ProofNode key={i} node={n} />)}
      {(tree.can_hoi_them || []).length > 0 && (
        <div style={{ fontSize: 12.5, marginTop: 6 }}>
          <strong>Cần hỏi thêm:</strong> {tree.can_hoi_them.join('; ')}
        </div>
      )}
    </div>
  )
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem('legalai_theme') || 'dark')
  const [tab, setTab] = useState('chat') // chat | laws | benchmark | about
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const [threads, setThreads] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]')
    } catch {
      return []
    }
  })
  const [activeThreadId, setActiveThreadId] = useState(null)

  const [input, setInput] = useState('')
  // 'full_ky_hieu' bật bộ máy suy luận ký hiệu và hiện Lộ trình chứng minh; trên 106 câu dev nó làm kết quả kém
  // đi (docs/NEURO_SYMBOLIC_2026-12-23.md mục 5), nên mặc định vẫn là 'full'.
  const mode = 'full'
  const [selectedCodes, setSelectedCodes] = useState([])
  const [lawModalOpen, setLawModalOpen] = useState(false)
  const [showTour, setShowTour] = useState(false)
  const [isStreaming, setIsStreaming] = useState(false)
  const [copiedId, setCopiedId] = useState(null)
  const [expandedIrac, setExpandedIrac] = useState({})

  const [health, setHealth] = useState(null)
  const [gpu, setGpu] = useState({ ready: false, warming: false, message: 'Chế độ ngủ · tự bật khi hỏi', model: 'qwen3.6:35b-a3b' })
  const [documents, setDocuments] = useState([])
  const [guidanceDocs, setGuidanceDocs] = useState([])
  const [demos, setDemos] = useState([])
  const [benchmark, setBenchmark] = useState([])

  // Law Viewer state
  const [lawQuery, setLawQuery] = useState('')
  const [lawCodeFilter, setLawCodeFilter] = useState('ALL')
  const [lawList, setLawList] = useState([])
  const [lawTotal, setLawTotal] = useState(0)
  const [selectedLaw, setSelectedLaw] = useState(null)
  const [lawLoading, setLawLoading] = useState(false)

  const abortRef = useRef(null)
  const chatEndRef = useRef(null)
  const lawSearchRef = useRef(null)
  const gpuIdleTimerRef = useRef(null)

  const markGpuWarmLocally = (modelName) => {
    setGpu((prev) => ({
      ...prev,
      ready: true,
      warming: false,
      model: modelName || prev.model,
      message: 'Modal GPU sẵn sàng (tự tắt sau 2 phút rảnh)',
    }))
    if (gpuIdleTimerRef.current) clearTimeout(gpuIdleTimerRef.current)
    gpuIdleTimerRef.current = setTimeout(() => {
      setGpu((prev) => ({
        ...prev,
        ready: false,
        warming: false,
        message: 'Chế độ ngủ · tự bật khi hỏi',
      }))
    }, 120000)
  }

  const handleManualWarmup = () => {
    setGpu((prev) => ({ ...prev, warming: true, message: 'Đang đánh thức GPU…' }))
    triggerWarmup().catch(() => {})
    fetchGpuStatus()
      .then((g) => {
        if (g.ready) {
          markGpuWarmLocally(g.model)
        } else {
          setGpu({ ...g, warming: false })
        }
      })
      .catch(() => {
        setGpu((prev) => ({ ...prev, warming: false }))
      })
  }

  useEffect(() => {
    document.documentElement.className = theme
    localStorage.setItem('legalai_theme', theme)
  }, [theme])

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads.slice(0, 20)))
    } catch {
      // ignore storage quota
    }
  }, [threads])

  // Initial load (no GPU polling so Modal scales to $0 after 5 min idle)
  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {})
    fetchCodes()
      .then((d) => {
        setDocuments(d.documents || [])
        setGuidanceDocs(d.guidance || [])
      })
      .catch(() => {})
    fetchDemos()
      .then((d) => {
        setDemos(d.demos || [])
        setBenchmark(d.benchmark || [])
      })
      .catch(() => {})

    return () => {
      if (gpuIdleTimerRef.current) clearTimeout(gpuIdleTimerRef.current)
    }
  }, [])

  // Keyboard shortcut '/' for law search
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === '/' && tab === 'laws' && document.activeElement !== lawSearchRef.current) {
        e.preventDefault()
        lawSearchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [tab])

  // Load laws directory when tab or filter changes
  useEffect(() => {
    if (tab !== 'laws') return
    const t = setTimeout(() => {
      fetchLaws({ q: lawQuery, code: lawCodeFilter, limit: 80 })
        .then((d) => {
          setLawList(d.items || [])
          setLawTotal(d.total || 0)
        })
        .catch(() => {})
    }, 150)
    return () => clearTimeout(t)
  }, [tab, lawQuery, lawCodeFilter])

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) || null,
    [threads, activeThreadId],
  )

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [activeThread?.messages?.length, isStreaming])

  const openLawInViewer = async (code, entry) => {
    setTab('laws')
    setMobileMenuOpen(false)
    setLawLoading(true)
    try {
      const detail = await fetchLawDetail(code, entry)
      setSelectedLaw(detail)
      setLawCodeFilter(detail.code)
    } catch {
      // fallback
    } finally {
      setLawLoading(false)
    }
  }

  const updateAiMessage = (threadId, msgId, updater) => {
    setThreads((prev) =>
      prev.map((t) => {
        if (t.id !== threadId) return t
        return {
          ...t,
          messages: t.messages.map((m) => (m.id === msgId ? updater(m) : m)),
        }
      }),
    )
  }

  const sendQuestion = async (overrideText = null, overrideMode = null) => {
    const text = (overrideText ?? input).trim()
    if (!text || isStreaming) return
    const runMode = overrideMode || mode
    setInput('')
    setTab('chat')

    let threadId = activeThreadId
    const userMsg = { id: `u_${Date.now()}`, role: 'user', text }
    const aiMsgId = `a_${Date.now() + 1}`
    const initialSteps = DEFAULT_STEPS.map((s) => ({ ...s, status: 'pending', detail: '', elapsedMs: null }))
    const aiMsg = {
      id: aiMsgId,
      role: 'assistant',
      mode: runMode,
      streaming: true,
      activeStep: 'dien_dat_lai',
      steps: initialSteps,
      streamText: '',
      result: null,
      error: null,
    }

    if (!threadId) {
      threadId = `th_${Date.now()}`
      const newThread = {
        id: threadId,
        title: text.slice(0, 56),
        createdAt: Date.now(),
        messages: [userMsg, aiMsg],
      }
      setThreads((prev) => [newThread, ...prev])
      setActiveThreadId(threadId)
    } else {
      setThreads((prev) =>
        prev.map((t) =>
          t.id === threadId ? { ...t, messages: [...t.messages, userMsg, aiMsg] } : t,
        ),
      )
    }

    setIsStreaming(true)
    const controller = new AbortController()
    abortRef.current = controller

    try {
      await askStream({
        question: text,
        mode: runMode,
        allowedCodes: selectedCodes.length ? selectedCodes : null,
        signal: controller.signal,
        onEvent: (ev) => {
          if (ev.event === 'start' && Array.isArray(ev.steps)) {
            updateAiMessage(threadId, aiMsgId, (m) => ({
              ...m,
              steps: ev.steps.map((s) => ({ ...s, status: 'pending', detail: '', elapsedMs: null })),
              activeStep: ev.steps[0]?.id || 'dien_dat_lai',
            }))
          } else if (ev.event === 'step') {
            updateAiMessage(threadId, aiMsgId, (m) => {
              const idx = m.steps.findIndex((s) => s.id === ev.step)
              const isPartial =
                (ev.step === 'tham_dinh' && ev.info?.xong < ev.info?.tong) ||
                (ev.step === 'cove' && ev.info?.status === 'running')
              const nextSteps = m.steps.map((s, i) => {
                if (s.id === ev.step) {
                  return {
                    ...s,
                    status: isPartial ? 'running' : 'done',
                    detail: formatStepDetail(ev.step, ev.info),
                    elapsedMs: ev.elapsed_ms,
                  }
                }
                if (i < idx && s.status !== 'done') {
                  return { ...s, status: 'done' }
                }
                return s
              })
              const nextActive = isPartial ? ev.step : m.steps[idx + 1]?.id || ev.step
              return { ...m, steps: nextSteps, activeStep: nextActive }
            })
          } else if (ev.event === 'token') {
            updateAiMessage(threadId, aiMsgId, (m) => ({
              ...m,
              streamText: (m.streamText || '') + (ev.delta || ''),
            }))
          } else if (ev.event === 'token_reset') {
            updateAiMessage(threadId, aiMsgId, (m) => ({
              ...m,
              streamText: '',
            }))
          } else if (ev.event === 'done') {
            markGpuWarmLocally()
            updateAiMessage(threadId, aiMsgId, (m) => ({
              ...m,
              streaming: false,
              activeStep: null,
              steps: m.steps.map((s) => ({ ...s, status: 'done' })),
              result: ev.result,
            }))
          } else if (ev.event === 'error') {
            updateAiMessage(threadId, aiMsgId, (m) => ({
              ...m,
              streaming: false,
              error: ev.message || 'Đã xảy ra lỗi khi gọi model trên Modal.',
            }))
          }
        },
      })
    } catch (err) {
      if (err.name !== 'AbortError') {
        updateAiMessage(threadId, aiMsgId, (m) => ({
          ...m,
          streaming: false,
          error: err.message || 'Mất kết nối tới server.',
        }))
      } else {
        updateAiMessage(threadId, aiMsgId, (m) => ({ ...m, streaming: false }))
      }
    } finally {
      setIsStreaming(false)
      abortRef.current = null
    }
  }

  const stopStream = () => {
    abortRef.current?.abort()
  }

  const startNewChat = () => {
    setActiveThreadId(null)
    setTab('chat')
    setMobileMenuOpen(false)
  }

  const copyText = (id, text) => {
    navigator.clipboard?.writeText(text)
    setCopiedId(id)
    setTimeout(() => setCopiedId(null), 1600)
  }

  const exportThreadMarkdown = () => {
    if (!activeThread) return
    const md = activeThread.messages
      .map((m) =>
        m.role === 'user'
          ? `## Câu hỏi\n\n${m.text}\n`
          : `## Tư vấn pháp lý\n\n${m.result?.answer || ''}\n\n**Căn cứ:** ${(m.result?.citations || []).join('; ')}\n`,
      )
      .join('\n---\n\n')
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `legalai-${activeThread.id}.md`
    a.click()
    URL.revokeObjectURL(url)
  }

  const renderComposer = (docked = false) => (
    <div className="composer-card">
      <textarea
        className="composer-input"
        placeholder="Nhập câu hỏi pháp lý của bạn... (Enter để gửi, Shift+Enter xuống dòng)"
        value={input}
        maxLength={5000}
        rows={docked ? 2 : 3}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            sendQuestion()
          }
        }}
      />
      <div className="composer-bar">
        <div className="composer-left">
          <button
            type="button"
            className={`law-filter-btn ${selectedCodes.length ? 'active' : ''}`}
            onClick={() => setLawModalOpen(true)}
          >
            <Scale size={14} />
            <span>
              {selectedCodes.length ? `Luật áp dụng (${selectedCodes.length})` : 'Luật áp dụng'}
            </span>
          </button>
        </div>
        <div className="composer-right">
          <span className="char-count">{input.length} / 5000</span>
          {isStreaming ? (
            <button type="button" className="send-btn stop" onClick={stopStream} title="Dừng">
              <Square size={14} fill="currentColor" />
            </button>
          ) : (
            <button
              type="button"
              className="send-btn"
              disabled={!input.trim()}
              onClick={() => sendQuestion()}
              title="Gửi câu hỏi"
            >
              <ArrowUp size={17} strokeWidth={2.5} />
            </button>
          )}
        </div>
      </div>
    </div>
  )

  return (
    <div className="app-shell">
      {/* Left Sidebar (emlaw.vn layout) */}
      <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''} ${mobileMenuOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-header">
          <div className="brand-mark" onClick={startNewChat}>
            <div className="brand-icon"><Scale size={17} /></div>
            {!sidebarCollapsed && <div className="brand-text">legal<span>ai</span></div>}
          </div>
          <button
            className="icon-btn"
            title={sidebarCollapsed ? 'Mở rộng sidebar' : 'Thu gọn sidebar'}
            onClick={() => setSidebarCollapsed((v) => !v)}
          >
            {sidebarCollapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
          </button>
        </div>

        <nav className="sidebar-nav">
          <button className={`nav-item ${tab === 'chat' ? 'active' : ''}`} onClick={() => { setTab('chat'); setMobileMenuOpen(false) }}>
            <MessageSquare size={17} />
            {!sidebarCollapsed && <span>Hỏi đáp pháp lý</span>}
          </button>
          <button className={`nav-item ${tab === 'laws' ? 'active' : ''}`} onClick={() => { setTab('laws'); setMobileMenuOpen(false) }}>
            <BookOpen size={17} />
            {!sidebarCollapsed && <span>Tra cứu văn bản</span>}
          </button>
          <button className={`nav-item ${tab === 'benchmark' ? 'active' : ''}`} onClick={() => { setTab('benchmark'); setMobileMenuOpen(false) }}>
            <BarChart3 size={17} />
            {!sidebarCollapsed && <span>Đánh giá 106 câu</span>}
          </button>
          <button className={`nav-item ${tab === 'about' ? 'active' : ''}`} onClick={() => { setTab('about'); setMobileMenuOpen(false) }}>
            <Info size={17} />
            {!sidebarCollapsed && <span>Giới thiệu</span>}
          </button>
        </nav>

        {!sidebarCollapsed && (
          <>
            <div className="sidebar-section-label">
              <span>Lịch sử hỏi đáp</span>
              <button className="icon-btn" style={{ width: 24, height: 24 }} onClick={startNewChat} title="Cuộc trò chuyện mới">
                <Plus size={14} />
              </button>
            </div>
            <div className="history-list">
              {threads.length === 0 ? (
                <div style={{ padding: '6px 10px', fontSize: 12, color: 'var(--text-faint)' }}>
                  Chưa có hội thoại nào
                </div>
              ) : (
                threads.map((t) => (
                  <div key={t.id} style={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                    <button
                      className={`history-item ${t.id === activeThreadId && tab === 'chat' ? 'active' : ''}`}
                      onClick={() => { setActiveThreadId(t.id); setTab('chat'); setMobileMenuOpen(false) }}
                    >
                      <MessageSquare size={13} style={{ flexShrink: 0 }} />
                      <span>{t.title}</span>
                    </button>
                    <button
                      className="icon-btn"
                      style={{ width: 24, height: 24 }}
                      title="Xóa"
                      onClick={() => {
                        setThreads((prev) => prev.filter((x) => x.id !== t.id))
                        if (activeThreadId === t.id) setActiveThreadId(null)
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </>
        )}

        <div className="sidebar-footer">
          {!sidebarCollapsed && (
            <div
              className="gpu-card"
              onClick={handleManualWarmup}
              title="Bấm để chủ động kiểm tra / đánh thức GPU Modal (tự tắt sau 2 phút rảnh)"
            >
              <div className="gpu-row">
                <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className={`status-dot ${gpu.ready ? 'green' : 'amber'}`} />
                  {gpu.ready ? 'Modal GPU sẵn sàng' : gpu.warming ? 'Đang đánh thức GPU…' : 'GPU chế độ ngủ ($0)'}
                </span>
                <RefreshCw size={12} style={{ color: 'var(--text-faint)' }} />
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: gpu.ready ? '100%' : gpu.warming ? '55%' : '20%', background: gpu.ready ? 'var(--green)' : 'var(--amber)' }} />
              </div>
              <div className="gpu-sub">
                {gpu.model} · {health ? `${health.nodes.law.toLocaleString('vi-VN')} điều luật · 23 văn bản` : '23 văn bản pháp lý'}
              </div>
            </div>
          )}

          <div className="footer-actions">
            {!sidebarCollapsed && (
              <button className="pill-blue-btn" onClick={() => setTab('laws')}>
                <FileText size={14} /> 23 Văn bản pháp lý
              </button>
            )}
            <button
              className="theme-btn"
              title={theme === 'dark' ? 'Chuyển sang giao diện Sáng' : 'Chuyển sang giao diện Tối'}
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            >
              {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        <header className={`topbar ${activeThread || tab !== 'chat' ? 'bordered' : ''}`}>
          <div className="topbar-left">
            <button className="icon-btn mobile-menu-btn" onClick={() => setMobileMenuOpen((v) => !v)}>
              <Menu size={19} />
            </button>
            {tab === 'chat' && activeThread && (
              <span style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--text-muted)' }}>
                {activeThread.title}
              </span>
            )}
            {tab === 'laws' && <span style={{ fontSize: 14, fontWeight: 700 }}>Tra cứu văn bản pháp luật ({lawTotal || health?.nodes?.law || 2136} điều)</span>}
            {tab === 'benchmark' && <span style={{ fontSize: 14, fontWeight: 700 }}>Đánh giá thực nghiệm trên 106 câu hỏi thực tế</span>}
            {tab === 'about' && <span style={{ fontSize: 14, fontWeight: 700 }}>Giới thiệu LegalGraphRAG v4</span>}
          </div>

          <div className="topbar-right">
            {tab === 'chat' && activeThread ? (
              <>
                <button className="top-pill" onClick={startNewChat}><Plus size={14} /> Mới</button>
                <button className="top-pill" onClick={exportThreadMarkdown}><Download size={14} /> Xuất</button>
              </>
            ) : (
              <>
                <button className="top-pill" onClick={() => setTab('laws')}>
                  <BookOpen size={13} /> {health?.nodes?.law || 2136} Điều luật
                </button>
                <button className="top-pill accent" onClick={() => setTab('about')}>
                  <Sparkles size={13} /> 7 Bước AI
                </button>
              </>
            )}
            <button className="icon-btn" title="Hướng dẫn sử dụng" onClick={() => setShowTour((v) => !v)}>
              <HelpCircle size={17} />
            </button>
          </div>
        </header>

        {showTour && (
          <div style={{ padding: '10px 20px', background: 'var(--brand-soft)', borderBottom: '1px solid var(--border)', fontSize: 12.5, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
            <div>
              <strong>Hướng dẫn nhanh:</strong> (1) Nhập câu hỏi pháp lý → (2) Bấm <em>Luật áp dụng</em> nếu muốn giới hạn văn bản → (3) Theo dõi trực tiếp 7 bước suy luận pháp lý &amp; gõ chữ thời gian thực → (4) Bấm trực tiếp vào các thẻ <code>[1] Điều ...</code> sau câu trả lời để đọc nguyên văn điều luật và Nghị quyết hướng dẫn.
            </div>
            <button className="icon-btn" onClick={() => setShowTour(false)}><X size={15} /></button>
          </div>
        )}

        {/* TAB 1: CHAT */}
        {tab === 'chat' && (
          <>
            <div className="chat-scroll">
              {!activeThread ? (
                <div className="hero-wrap">
                  <h1 className="hero-title">
                    Thắc mắc pháp lý? Hỏi <span>LegalAI</span> thôi.
                  </h1>
                  <p className="hero-sub">
                    Trợ lý suy luận pháp lý 7 bước trên Đồ thị Tri thức — tra cứu trực tiếp trên 23 văn bản pháp lý Việt Nam (9 văn bản quy phạm · 2.136 điều luật &amp; 14 Nghị quyết/Công văn TANDTC), trích dẫn nguyên văn điều/khoản/điểm.
                  </p>
                  {renderComposer(false)}

                  <div className="demo-grid">
                    {(demos.length ? demos.slice(0, 4) : []).map((d, i) => (
                      <button key={i} className="demo-chip" onClick={() => sendQuestion(d.text)}>
                        <div className="demo-chip-title">
                          <Sparkles size={13} style={{ color: 'var(--brand)', flexShrink: 0 }} />
                          <span>{d.title.replace(/^⭐\s*/, '')}</span>
                        </div>
                        <div className="demo-chip-text">{d.text}</div>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="thread-wrap">
                  {activeThread.messages.map((m) =>
                    m.role === 'user' ? (
                      <div key={m.id} className="msg-user-wrap">
                        <div className="msg-user-bubble">{m.text}</div>
                        <div className="action-group">
                          <button className="ghost-btn" onClick={() => copyText(m.id, m.text)}>
                            {copiedId === m.id ? <Check size={12} /> : <Copy size={12} />}
                            {copiedId === m.id ? 'Đã chép' : 'Sao chép'}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div key={m.id} className="msg-ai-wrap">
                        <ReasoningTimeline
                          steps={m.steps}
                          activeStep={m.activeStep}
                          streaming={m.streaming}
                          totalSeconds={m.result?.seconds}
                        />

                        {m.error && (
                          <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--red-soft)', color: 'var(--red)', fontSize: 13.5 }}>
                            Lỗi: {m.error}
                          </div>
                        )}

                        {m.streaming && m.streamText && !m.result && (
                          <div className="answer-prose">
                            {m.streamText}
                            <span className="stream-cursor" />
                          </div>
                        )}

                        {m.result && (
                          <>
                            <div className="badge-row">
                              {(m.result.crimes || []).map((cr, idx) => (
                                <span key={idx} className="badge orange"><Scale size={12} /> {cr}</span>
                              ))}
                              {m.result.seconds != null && (
                                <span className="badge blue"><Clock size={12} /> {m.result.seconds.toFixed(1)}s</span>
                              )}
                              <span className="badge green">
                                <ShieldCheck size={12} />
                                {m.result.citation_checks?.every((c) => c.trong_tai_lieu)
                                  ? '100% trích dẫn xác thực'
                                  : 'Đã hậu kiểm trích dẫn'}
                              </span>
                            </div>

                            <div className="answer-prose">{m.result.answer}</div>

                            {m.result.symbolic?.length > 0 && (
                              <div className="irac-box">
                                <div style={{ fontWeight: 700, fontSize: 12, color: 'var(--green)' }}>
                                  KIỂM CHỨNG SỐ LIỆU & QUY TẮC CỨNG
                                </div>
                                {m.result.symbolic.map((f, i) => (
                                  <div key={i} style={{ fontSize: 12.5 }}>• {f}</div>
                                ))}
                              </div>
                            )}

                            {m.result.proof?.lo_trinh?.goc?.length > 0 && <ProofRoadmap proof={m.result.proof} />}

                            {(m.result.citation_details?.length > 0 || m.result.citations?.length > 0) && (
                              <div className="citations-box">
                                <div className="citations-title">Căn cứ pháp lý trích dẫn (bấm để xem nguyên văn)</div>
                                <div className="citations-list">
                                  {(m.result.citation_details || []).map((c, idx) => (
                                    <button
                                      key={idx}
                                      className="cite-pill"
                                      onClick={() => c.exists && openLawInViewer(c.code, c.dieu)}
                                      title={c.trich_dan || 'Xem nguyên văn điều luật'}
                                    >
                                      <span>[{idx + 1}]</span>
                                      <span>
                                        Điều {c.dieu}
                                        {c.khoan ? ` k${c.khoan}` : ''}
                                        {c.diem ? ` đ${c.diem}` : ''} {c.luat}
                                      </span>
                                    </button>
                                  ))}
                                </div>
                              </div>
                            )}

                            {m.result.irac && Object.keys(m.result.irac).length > 0 && (
                              <div>
                                <button
                                  className="ghost-btn"
                                  onClick={() => setExpandedIrac((prev) => ({ ...prev, [m.id]: !prev[m.id] }))}
                                >
                                  {expandedIrac[m.id] ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                  Xem chuỗi suy luận chuẩn luật sư (IRAC)
                                </button>
                                {expandedIrac[m.id] && (
                                  <div className="irac-box" style={{ marginTop: 8 }}>
                                    {m.result.irac.van_de && <div className="irac-row"><strong>Vấn đề pháp lý: </strong>{m.result.irac.van_de}</div>}
                                    {m.result.irac.yeu_to_cau_thanh && <div className="irac-row"><strong>Yếu tố cấu thành: </strong>{m.result.irac.yeu_to_cau_thanh}</div>}
                                    {m.result.irac.gia_thuyet_doi_lap && <div className="irac-row"><strong>Giả thuyết đối lập: </strong>{m.result.irac.gia_thuyet_doi_lap}</div>}
                                    {m.result.irac.kiem_tra_so_lieu && <div className="irac-row"><strong>Đối chiếu số liệu: </strong>{m.result.irac.kiem_tra_so_lieu}</div>}
                                  </div>
                                )}
                              </div>
                            )}

                            <div className="msg-actions">
                              <div className="action-group">
                                <button className="ghost-btn" onClick={() => copyText(m.id, m.result.answer)}>
                                  {copiedId === m.id ? <Check size={13} /> : <Copy size={13} />}
                                  {copiedId === m.id ? 'Đã chép' : 'Sao chép'}
                                </button>
                                <button
                                  className="ghost-btn"
                                  disabled={isStreaming}
                                  onClick={() => {
                                    const idx = activeThread.messages.findIndex((x) => x.id === m.id)
                                    const prevUser = activeThread.messages[idx - 1]
                                    if (prevUser?.role === 'user') sendQuestion(prevUser.text, 'full')
                                  }}
                                >
                                  <RefreshCw size={13} /> Phân tích lại
                                </button>
                              </div>
                              <span style={{ fontSize: 11.5, color: 'var(--text-faint)' }}>
                                7 bước suy luận đầy đủ (IRAC + CoVe)
                              </span>
                            </div>
                          </>
                        )}
                      </div>
                    ),
                  )}
                  <div ref={chatEndRef} />
                </div>
              )}
            </div>

            {activeThread && (
              <div className="docked-composer">
                {renderComposer(true)}
                <div className="disclaimer">
                  Thông tin do AI tổng hợp từ văn bản pháp luật Việt Nam phục vụ tham khảo, không thay thế tư vấn pháp lý chính thức của Luật sư.
                </div>
              </div>
            )}
          </>
        )}

        {/* TAB 2: 3-PANE LAW VIEWER (emlaw.vn /tra-cuu-van-ban-phap-luat-moi) */}
        {tab === 'laws' && (
          <div className="laws-view">
            <div className="laws-list-pane">
              <div className="laws-search-head">
                <div className="search-box">
                  <Search size={15} style={{ color: 'var(--text-faint)' }} />
                  <input
                    ref={lawSearchRef}
                    placeholder="Tìm điều luật (phím / · vd: Điều 174, án treo, định giá)..."
                    value={lawQuery}
                    onChange={(e) => setLawQuery(e.target.value)}
                  />
                </div>
                <div className="filter-pills">
                  <button
                    className={`filter-pill ${lawCodeFilter === 'ALL' ? 'active' : ''}`}
                    onClick={() => setLawCodeFilter('ALL')}
                  >
                    Tất cả
                  </button>
                  {documents.map((d) => (
                    <button
                      key={d.code}
                      className={`filter-pill ${lawCodeFilter === d.code ? 'active' : ''}`}
                      onClick={() => setLawCodeFilter(d.code)}
                    >
                      {d.code}
                    </button>
                  ))}
                </div>
              </div>
              <div className="laws-scroll">
                {lawList.map((item) => (
                  <button
                    key={`${item.code}:${item.entry}`}
                    className={`law-list-card ${selectedLaw?.code === item.code && selectedLaw?.entry === item.entry ? 'active' : ''}`}
                    onClick={() => openLawInViewer(item.code, item.entry)}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                      <span style={{ fontWeight: 700, fontSize: 13, color: 'var(--brand)' }}>{item.label}</span>
                      {item.guidance_count > 0 && (
                        <span className="badge green" style={{ fontSize: 10.5, padding: '2px 7px' }}>
                          {item.guidance_count} hướng dẫn
                        </span>
                      )}
                    </div>
                    <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{item.title}</div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {item.snippet}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="law-detail-pane">
              {lawLoading ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-muted)' }}>
                  <Loader2 size={16} className="spin" /> Đang tải nguyên văn điều luật...
                </div>
              ) : selectedLaw ? (
                <>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 14, flexWrap: 'wrap' }}>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                        <span className="badge orange">{selectedLaw.code_name}</span>
                        <span className="badge green">Còn hiệu lực</span>
                      </div>
                      <h2 style={{ margin: 0, fontSize: 21 }}>
                        Điều {selectedLaw.entry}. {selectedLaw.title}
                      </h2>
                    </div>
                    <button
                      className="primary-btn"
                      onClick={() => {
                        setInput(`Giải thích chi tiết và điều kiện áp dụng ${selectedLaw.label} (${selectedLaw.title})?`)
                        setTab('chat')
                      }}
                    >
                      Hỏi AI về điều này
                    </button>
                  </div>
                  <div className="verbatim-text">{selectedLaw.text}</div>
                </>
              ) : (
                <div style={{ color: 'var(--text-muted)', paddingTop: 40, textAlign: 'center' }}>
                  <BookOpen size={36} style={{ opacity: 0.35, marginBottom: 10 }} />
                  <div>Chọn một điều luật bên trái để xem nguyên văn, Nghị quyết hướng dẫn và các điều liên kết trên đồ thị.</div>
                </div>
              )}
            </div>

            <div className="law-related-pane">
              <div style={{ fontWeight: 700, fontSize: 13.5 }}>
                Hướng dẫn áp dụng ({selectedLaw?.guidance?.length || 0})
              </div>
              {(selectedLaw?.guidance || []).length === 0 ? (
                <div style={{ fontSize: 12, color: 'var(--text-faint)' }}>Chưa có Nghị quyết / Công văn gắn riêng cho điều này.</div>
              ) : (
                selectedLaw.guidance.map((g, i) => (
                  <div key={i} style={{ padding: 10, borderRadius: 10, background: 'var(--amber-soft)', border: '1px solid rgba(245,158,11,0.3)', fontSize: 12 }}>
                    <div style={{ fontWeight: 700, color: 'var(--amber)', marginBottom: 4 }}>{g.id}</div>
                    <div style={{ color: 'var(--text)', lineHeight: 1.5 }}>{g.text.slice(0, 320)}{g.text.length > 320 ? '…' : ''}</div>
                  </div>
                ))
              )}

              <div style={{ fontWeight: 700, fontSize: 13.5, marginTop: 8 }}>
                Điều luật liên kết ({selectedLaw?.related?.length || 0})
              </div>
              {(selectedLaw?.related || []).map((rel, i) => (
                <button
                  key={i}
                  className="law-list-card"
                  onClick={() => openLawInViewer(rel.code, rel.entry)}
                >
                  <div style={{ fontSize: 11, color: 'var(--blue)', fontWeight: 600 }}>{rel.relation}</div>
                  <div style={{ fontWeight: 600, fontSize: 12.5 }}>{rel.label}</div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{rel.title}</div>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* TAB 3: BENCHMARK */}
        {tab === 'benchmark' && (
          <div className="page-scroll">
            <div className="page-container">
              <h2 style={{ marginTop: 0 }}>Tiến hóa chất lượng trên 106 câu hỏi thực tế</h2>
              <p style={{ color: 'var(--text-muted)', marginBottom: 20 }}>
                Đánh giá xuyên suốt trên tập phát triển 106 câu từ các mô hình cơ sở (8B, 9B, 35B) đến kiến trúc suy luận 7 bước LegalGraphRAG v4 (0 rule Hop-2, 23 văn bản pháp lý / 2.136 điều luật).
              </p>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Phiên bản</th>
                    <th>Đạt (ok)</th>
                    <th>Cần hỏi</th>
                    <th>Chưa đạt (not)</th>
                    <th>% Đạt / 106</th>
                    <th>Chính xác câu rõ</th>
                  </tr>
                </thead>
                <tbody>
                  {benchmark.map((row, idx) => (
                    <tr key={idx} style={idx >= benchmark.length - 2 ? { fontWeight: 600 } : undefined}>
                      <td>{row['Phiên bản']}</td>
                      <td style={{ color: 'var(--green)' }}>{row['Đạt (ok)']}</td>
                      <td>{row['Cần hỏi']}</td>
                      <td style={{ color: row['Sai (not)'] <= 5 ? 'var(--green)' : 'var(--amber)' }}>{row['Sai (not)']}</td>
                      <td>{row['% Đạt / 106']}</td>
                      <td style={{ color: 'var(--brand)' }}>{row['Chính xác câu rõ']}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB 4: ABOUT (emlaw.vn /gioi-thieu style) */}
        {tab === 'about' && (
          <div className="page-scroll">
            <div className="page-container">
              <div className="about-hero">
                <span className="badge orange" style={{ marginBottom: 12 }}>LegalGraphRAG v4 · Neuro-Symbolic AI</span>
                <h1 style={{ fontSize: 34, margin: '6px 0 10px', color: 'var(--brand)', fontWeight: 800 }}>
                  AI pháp luật hình sự chuyên sâu
                </h1>
                <p style={{ maxWidth: 640, margin: '0 auto 20px', color: 'var(--text-muted)', fontSize: 15, lineHeight: 1.6 }}>
                  Kết hợp Đồ thị Tri thức Pháp lý (HierarGraph), thuật toán lan truyền Personalized PageRank, Agentic Coverage Critic, bộ tính toán quy tắc cứng và Hậu kiểm 2 tầng CoVe.
                </p>
                <div style={{ display: 'flex', justifyContent: 'center', gap: 10 }}>
                  <button className="primary-btn" onClick={() => setTab('chat')}>Trải nghiệm ngay →</button>
                  <button className="ghost-btn" style={{ height: 36 }} onClick={() => setTab('laws')}>Xem 23 văn bản pháp lý</button>
                </div>

                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="metric-val">{(documents.length + guidanceDocs.length) || 23}</div>
                    <div className="metric-lbl">Văn bản pháp lý (9 luật · 14 hướng dẫn)</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-val">{(health?.nodes?.law || 2136).toLocaleString('vi-VN')}</div>
                    <div className="metric-lbl">Điều luật trong đồ thị</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-val">{(health?.nodes?.case || 2169).toLocaleString('vi-VN')}</div>
                    <div className="metric-lbl">Bản án hình sự thực tế</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-val">94.3%</div>
                    <div className="metric-lbl">Chính xác câu rõ (v4 sạch)</div>
                  </div>
                </div>
              </div>

              <h3 style={{ marginBottom: 6 }}>
                1. {documents.length || 9} Văn bản quy phạm pháp luật ({(health?.nodes?.law || 2136).toLocaleString('vi-VN')} điều luật)
              </h3>
              <p style={{ color: 'var(--text-muted)', fontSize: 13, marginTop: 0, marginBottom: 12 }}>
                Phủ trọn 10 văn bản cốt lõi do luật sư đề xuất (7 văn bản quy phạm + 3 Nghị quyết trọng tâm) cùng 2 luật chuyên sâu thi hành hình sự.
              </p>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 10, marginBottom: 24 }}>
                {documents.map((d) => (
                  <div key={d.code} style={{ padding: 14, borderRadius: 12, background: 'var(--bg-card)', border: '1px solid var(--border)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 6, flexWrap: 'wrap' }}>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <span className="badge blue">{d.loai}</span>
                        {d.core10 === 'true' && <span className="badge orange">10 cốt lõi</span>}
                      </div>
                      <span className="badge green">{d.article_count ? `${d.article_count} điều` : d.status}</span>
                    </div>
                    <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 4 }}>{d.name}</div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                      Số hiệu: {d.so_hieu} · {d.ngay_ban_hanh}
                    </div>
                  </div>
                ))}
              </div>

              <h3 style={{ marginBottom: 6 }}>
                2. {guidanceDocs.length || 14} Văn bản hướng dẫn TANDTC (8 Nghị quyết · 6 Công văn · {health?.nodes?.guidance || 337} nút tĩnh)
              </h3>
              <p style={{ color: 'var(--text-muted)', fontSize: 13, marginTop: 0, marginBottom: 12 }}>
                Mô hình hóa thành {health?.nodes?.guidance || 337} nút hướng dẫn bậc nhất (vector 768 chiều lưu tĩnh trong đồ thị &amp; Neo4j) nối tới 108 điều luật qua {health?.edges?.INTERPRETS || 480} cạnh INTERPRETS.
              </p>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 10 }}>
                {guidanceDocs.map((d) => (
                  <div key={d.code} style={{ padding: 14, borderRadius: 12, background: 'var(--bg-card)', border: '1px solid var(--border)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 6, flexWrap: 'wrap' }}>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <span className="badge blue">{d.loai}</span>
                        {d.core10 === 'true' && <span className="badge orange">10 cốt lõi</span>}
                      </div>
                      <span className="badge green">{d.entry_count ? `${d.entry_count} mục` : d.status}</span>
                    </div>
                    <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 4 }}>{d.name}</div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                      Số hiệu: {d.so_hieu} · {d.ngay_ban_hanh}{d.target ? ` · ${d.target}` : ''}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </main>

      <FocusLawModal
        open={lawModalOpen}
        onClose={() => setLawModalOpen(false)}
        documents={documents}
        selectedCodes={selectedCodes}
        onApply={setSelectedCodes}
      />
    </div>
  )
}
