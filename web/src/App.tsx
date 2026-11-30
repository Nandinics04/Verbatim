import { useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import Markdown from 'react-markdown'
import {
  ApiError,
  askQuestion,
  can,
  clearSession,
  diarizeAudio,
  fetchDocuments,
  fetchMe,
  fetchPdfPage,
  getStoredUser,
  getToken,
  loadAmi,
  loadEnterprise,
  login,
  logout,
  transcribeAudio,
  uploadMeetingJson,
  uploadPdf,
} from './api'
import type {
  AskResponse,
  AuthUser,
  DocumentItem,
  EngineStatus,
  PdfPage,
  SourceHit,
} from './types'
import { applyTheme, resolveTheme, toggleTheme, type ThemeMode } from './theme'
import './index.css'

const SAMPLE =
  'Can we refund $400 on an enterprise R-14 ticket, and who owns the follow-up?'

function groupDocuments(docs: DocumentItem[]) {
  const groups = new Map<string, DocumentItem[]>()
  for (const doc of docs) {
    const list = groups.get(doc.group) ?? []
    list.push(doc)
    groups.set(doc.group, list)
  }
  return [...groups.entries()]
}

function DocIcon({ sourceType }: { sourceType: string }) {
  if (sourceType === 'pdf') {
    return (
      <svg className="doc-icon pdf" viewBox="0 0 24 24" aria-hidden="true">
        <path
          fill="currentColor"
          d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zm0 2.5L17.5 8H14z"
        />
        <path fill="#fff" d="M8 12h8v1.5H8zm0 3h8v1.5H8zm0 3h5v1.5H8z" opacity=".85" />
      </svg>
    )
  }
  if (
    sourceType === 'meeting' ||
    sourceType === 'audio' ||
    sourceType === 'ami' ||
    sourceType === 'fireflies'
  ) {
    return (
      <svg className="doc-icon meeting" viewBox="0 0 24 24" aria-hidden="true">
        <path
          fill="currentColor"
          d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zm0 2.5L17.5 8H14z"
        />
        <path fill="#fff" d="M9 13h2v5H9zm4-2h2v7h-2z" opacity=".9" />
      </svg>
    )
  }
  return (
    <svg className="doc-icon wiki" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="currentColor"
        d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zm0 2.5L17.5 8H14z"
      />
      <path fill="#fff" d="M8 12h8v1.4H8zm0 3.1h8v1.4H8zm0 3.1h5v1.4H8z" opacity=".85" />
    </svg>
  )
}

function sourceFileLabel(source: SourceHit): string {
  const citation = source.citation
  const fileName =
    (typeof citation.file_name === 'string' && citation.file_name) ||
    (typeof citation.title === 'string' && citation.title) ||
    (typeof citation.section_path === 'string' && citation.section_path) ||
    (typeof citation.meeting_id === 'string' &&
      String(citation.meeting_id).replace(/^audio-/, '') + '.wav') ||
    source.chunk_id
  return fileName
}

function sourceDisplayLabel(source: SourceHit): string {
  const citation = source.citation
  const timestamp =
    typeof citation.timestamp === 'string' ? citation.timestamp : ''
  const speaker =
    typeof citation.speaker === 'string' ? citation.speaker.trim() : ''
  const fileName = sourceFileLabel(source)
  if (!speaker || speaker.toLowerCase() === 'unknown') {
    return timestamp ? `${fileName} · ${timestamp}` : fileName
  }
  return timestamp ? `${speaker} · ${timestamp}` : speaker
}

function injectCitePills(
  children: ReactNode,
  sources: SourceHit[],
  sentences: AskResponse['answer']['sentences'],
  selectedChunkId: string | null,
  onCite: (chunkId: string) => void,
): ReactNode {
  if (typeof children === 'string') {
    const parts = children.split(/(\[\d+\])/g)
    return parts.map((part, index) => {
      const match = /^\[(\d+)\]$/.exec(part)
      if (!match) return <span key={`t-${index}`}>{part}</span>
      const marker = Number(match[1])
      const source =
        sources.find((item) => item.index === marker) ?? sources[marker - 1]
      const chunkId = source?.chunk_id ?? sentences[marker - 1]?.chunk_id
      if (!chunkId) return <span key={`c-${index}`}>{part}</span>
      return (
        <button
          key={`c-${index}`}
          className={`cite ${selectedChunkId === chunkId ? 'selected' : ''}`}
          type="button"
          onClick={() => onCite(chunkId)}
        >
          [{marker}]
        </button>
      )
    })
  }
  if (Array.isArray(children)) {
    return children.map((child, index) => (
      <span key={`n-${index}`}>
        {injectCitePills(child, sources, sentences, selectedChunkId, onCite)}
      </span>
    ))
  }
  return children
}

function viewerHeading(source: SourceHit | null, pdfPage: PdfPage | null) {
  if (!source) return 'Source Viewer'
  const citation = source.citation
  const fileName = sourceFileLabel(source)
  const timestamp =
    typeof citation.timestamp === 'string' ? citation.timestamp : ''
  const speaker =
    typeof citation.speaker === 'string' ? citation.speaker.trim() : ''
  if (pdfPage) return `Source Viewer — ${fileName}`
  if (!speaker || speaker.toLowerCase() === 'unknown') {
    return timestamp
      ? `Source Viewer — ${fileName} (${timestamp})`
      : `Source Viewer — ${fileName}`
  }
  return timestamp
    ? `Source Viewer — ${speaker} (${timestamp})`
    : `Source Viewer — ${speaker}`
}

export default function App() {
  const [user, setUser] = useState<AuthUser | null>(null)
  const [status, setStatus] = useState<EngineStatus | null>(null)
  const [authChecking, setAuthChecking] = useState(true)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [docQuery, setDocQuery] = useState('')
  const [question, setQuestion] = useState(SAMPLE)
  const [followup, setFollowup] = useState('')
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [busyElapsed, setBusyElapsed] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<AskResponse | null>(null)
  const [claimsOpen, setClaimsOpen] = useState(false)
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null)
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)
  const [viewerOpen, setViewerOpen] = useState(false)
  const [pdfPage, setPdfPage] = useState<PdfPage | null>(null)
  const [uploadMenuOpen, setUploadMenuOpen] = useState(false)
  const [moreOpen, setMoreOpen] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [traceOpen, setTraceOpen] = useState(true)
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({})
  const [diarizationNote, setDiarizationNote] = useState<string | null>(null)
  const [theme, setThemeMode] = useState<ThemeMode>(() => resolveTheme())
  const pdfInputRef = useRef<HTMLInputElement>(null)
  const audioInputRef = useRef<HTMLInputElement>(null)
  const meetingInputRef = useRef<HTMLInputElement>(null)
  const diarizeInputRef = useRef<HTMLInputElement>(null)

  async function refreshDocuments() {
    const docs = await fetchDocuments()
    setDocuments(docs)
  }

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  function onToggleTheme() {
    setThemeMode((current) => toggleTheme(current))
  }

  useEffect(() => {
    const token = getToken()
    const cached = getStoredUser()
    if (!token) {
      clearSession()
      setUser(null)
      setAuthChecking(false)
      return
    }
    if (cached) setUser(cached)
    fetchMe()
      .then(async (data) => {
        setUser(data.user)
        setStatus(data.status)
        await refreshDocuments()
      })
      .catch(() => {
        clearSession()
        setUser(null)
        setDocuments([])
      })
      .finally(() => setAuthChecking(false))
  }, [])

  const enabledIds = useMemo(() => {
    // Until the catalog loads, leave filtering off (search everything).
    if (documents.length === 0) return null
    return documents.filter((doc) => doc.enabled).map((doc) => doc.id)
  }, [documents])

  const filteredGroups = useMemo(() => {
    const needle = docQuery.trim().toLowerCase()
    const filtered = needle
      ? documents.filter(
          (doc) =>
            doc.title.toLowerCase().includes(needle) ||
            doc.subtitle.toLowerCase().includes(needle),
        )
      : documents
    return groupDocuments(filtered)
  }, [documents, docQuery])

  const selectedSource =
    result?.sources.find((source) => source.chunk_id === selectedChunkId) ??
    result?.sources[0] ??
    null

  useEffect(() => {
    if (!selectedSource) {
      setPdfPage(null)
      return
    }
    const citation = selectedSource.citation
    const fileId = (citation.file_id || citation.doc_id || citation.meeting_id) as
      | string
      | undefined
    if (fileId) setSelectedDocId(fileId)
    const page = citation.page as number | undefined
    if (selectedSource.source_type === 'pdf' && fileId && page) {
      if (typeof citation.page_text === 'string') {
        setPdfPage({
          file_id: fileId,
          page,
          page_count: Number(citation.page_count ?? page),
          text: String(citation.page_text),
        })
        return
      }
      fetchPdfPage(fileId, page)
        .then(setPdfPage)
        .catch(() => setPdfPage(null))
    } else {
      setPdfPage(null)
    }
  }, [selectedSource])

  async function onLogin(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setBusy('login')
    try {
      const data = await login(username.trim(), password)
      setUser(data.user)
      const me = await fetchMe()
      setStatus(me.status)
      await refreshDocuments()
      setPassword('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed')
    } finally {
      setBusy(null)
    }
  }

  async function onLogout() {
    try {
      await logout()
    } finally {
      setUser(null)
      setDocuments([])
      setResult(null)
      setStatus(null)
      setSelectedDocId(null)
      setMoreOpen(false)
      setUploadMenuOpen(false)
    }
  }

  function handleAuthError(err: unknown, fallback: string) {
    if (err instanceof ApiError && err.status === 401) {
      setUser(null)
      setDocuments([])
      setResult(null)
      setError('Session expired. Sign in again.')
      return
    }
    if (err instanceof ApiError && err.status === 403) {
      setError(err.message)
      return
    }
    setError(err instanceof Error ? err.message : fallback)
  }

  async function runAsk(nextQuestion: string) {
    const trimmed = nextQuestion.trim()
    if (!trimmed || loading) return
    setLoading(true)
    setError(null)
    try {
      const response = await askQuestion(trimmed, enabledIds)
      setResult(response)
      setClaimsOpen(false)
      if (response.langsmith) {
        setStatus((prev) =>
          prev
            ? { ...prev, langsmith: response.langsmith!, mode: response.mode ?? prev.mode }
            : prev,
        )
      }
      setSelectedChunkId(response.sources[0]?.chunk_id ?? null)
      setViewerOpen(Boolean(response.sources.length))
      setQuestion(trimmed)
      setFollowup('')
    } catch (err) {
      handleAuthError(err, 'Ask failed')
    } finally {
      setLoading(false)
    }
  }

  function onAsk(event: FormEvent) {
    event.preventDefault()
    void runAsk(question)
  }

  function onFollowup(event: FormEvent) {
    event.preventDefault()
    void runAsk(followup || question)
  }

  function toggleDoc(id: string) {
    setDocuments((prev) =>
      prev.map((doc) =>
        doc.id === id ? { ...doc, enabled: !doc.enabled } : doc,
      ),
    )
  }

  function toggleGroup(group: string) {
    setCollapsedGroups((prev) => ({ ...prev, [group]: !prev[group] }))
  }

  useEffect(() => {
    if (!busy) {
      setBusyElapsed(0)
      return
    }
    setBusyElapsed(0)
    const started = Date.now()
    const timer = window.setInterval(() => {
      setBusyElapsed(Math.floor((Date.now() - started) / 1000))
    }, 1000)
    return () => window.clearInterval(timer)
  }, [busy])

  async function runAction(label: string, action: () => Promise<void>) {
    setBusy(label)
    setError(null)
    setUploadMenuOpen(false)
    setMoreOpen(false)
    try {
      await action()
      await refreshDocuments()
      const me = await fetchMe()
      setStatus(me.status)
    } catch (err) {
      handleAuthError(err, `${label} failed`)
    } finally {
      setBusy(null)
    }
  }

  function busyLabel(kind: string | null): string {
    if (!kind) return ''
    const labels: Record<string, string> = {
      whisper: 'Transcribing audio',
      diarize: 'Diarizing audio',
      pdf: 'Uploading PDF',
      meeting: 'Uploading meeting JSON',
      enterprise: 'Loading EnterpriseRAG',
      ami: 'Loading AMI',
    }
    const base = labels[kind] ?? `Working: ${kind}`
    return busyElapsed > 0 ? `${base}… ${busyElapsed}s` : `${base}…`
  }

  async function onPdfSelected(file: File | undefined) {
    if (!file) return
    await runAction('pdf', async () => {
      await uploadPdf(file)
    })
  }

  async function onAudioSelected(file: File | undefined) {
    if (!file) {
      setError('No audio file selected. Pick a .wav/.mp3/.m4a file.')
      return
    }
    const name = file.name.toLowerCase()
    const looksAudio =
      /\.(wav|mp3|m4a|webm|ogg|flac|mpeg|mpga)$/i.test(name) ||
      (file.type || '').startsWith('audio/')
    if (!looksAudio) {
      setError('Please upload a real audio file (.wav, .mp3, .m4a, .webm, .ogg, .flac).')
      return
    }
    // Catch HTML error pages saved with an audio extension before upload.
    try {
      const head = new TextDecoder()
        .decode(await file.slice(0, 256).arrayBuffer())
        .trimStart()
        .toLowerCase()
      if (
        head.startsWith('<!do') ||
        head.startsWith('<html') ||
        head.includes('<!doctype') ||
        head.includes('<html')
      ) {
        setError(
          'That file is an HTML webpage, not audio (often a failed download). Export/record a real .wav/.mp3 and try again.',
        )
        return
      }
    } catch {
      // If we cannot sniff, still attempt server-side validation.
    }
    setError(null)
    await runAction('whisper', async () => {
      await transcribeAudio(file)
    })
  }

  async function onMeetingSelected(file: File | undefined) {
    if (!file) return
    await runAction('meeting', async () => {
      await uploadMeetingJson(file)
    })
  }

  async function onDiarizeSelected(file: File | undefined) {
    if (!file) return
    await runAction('diarize', async () => {
      const data = await diarizeAudio(file)
      const speakers = new Set(data.segments.map((segment) => segment.speaker))
      const summary = `${data.segments.length} segments · ${speakers.size} speaker(s) · ${data.engine}`
      setDiarizationNote(
        data.warning ? `${summary}. ${data.warning}` : summary,
      )
    })
  }

  function ThemeToggleButton({ className = 'rail-btn' }: { className?: string }) {
    const isDark = theme === 'dark'
    return (
      <button
        className={className}
        type="button"
        title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
        aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
        onClick={onToggleTheme}
      >
        {isDark ? (
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path
              fill="currentColor"
              d="M12 4.5a1 1 0 0 1 1 1V7a1 1 0 1 1-2 0V5.5a1 1 0 0 1 1-1zm0 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zm7.5-2.5a1 1 0 1 1 0-2H21a1 1 0 1 1 0 2h-1.5zM4.5 13a1 1 0 1 1 0-2H3a1 1 0 1 1 0 2h1.5zm12.95 5.45a1 1 0 0 1 0-1.41l1.06-1.06a1 1 0 1 1 1.41 1.41l-1.06 1.06a1 1 0 0 1-1.41 0zM5.49 7.02a1 1 0 0 1 0-1.41L6.55 4.55A1 1 0 0 1 7.96 5.96L6.9 7.02a1 1 0 0 1-1.41 0zm12.02-1.47a1 1 0 0 1 1.41 0l1.06 1.06a1 1 0 1 1-1.41 1.41L17.51 6.96a1 1 0 0 1 0-1.41zM5.49 16.98a1 1 0 0 1 1.41 0l1.06 1.06a1 1 0 1 1-1.41 1.41L5.49 18.39a1 1 0 0 1 0-1.41zM12 17a1 1 0 0 1 1 1v1.5a1 1 0 1 1-2 0V18a1 1 0 0 1 1-1z"
            />
          </svg>
        ) : (
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path
              fill="currentColor"
              d="M12.4 2.1a1 1 0 0 1 1.1 1.2A7.5 7.5 0 1 0 19.7 14a1 1 0 0 1 1.5 1.1A9.5 9.5 0 1 1 11.3 2a1 1 0 0 1 1.1.1z"
            />
          </svg>
        )}
      </button>
    )
  }

  if (authChecking) {
    return (
      <div className="login-shell">
        <ThemeToggleButton className="rail-btn login-theme-btn" />
        <div className="login-card">Checking session…</div>
      </div>
    )
  }

  if (!user) {
    return (
      <div className="login-shell">
        <ThemeToggleButton className="rail-btn login-theme-btn" />
        <form className="login-card" onSubmit={onLogin}>
          <div className="login-brand">
            <img className="login-logo" src="/logo.png" alt="" />
            <div className="brand">Verbatim AI</div>
          </div>
          <label>
            Username
            <input
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              required
            />
          </label>
          <label>
            Password
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              required
            />
          </label>
          {error && <p className="error">{error}</p>}
          <button className="send-btn" type="submit" disabled={busy === 'login'}>
            {busy === 'login' ? 'Signing in…' : 'Sign in'}
          </button>
          <p className="login-hint">
            Demo accounts — admin/admin123 · verbatim/verbatim · viewer/viewer123
          </p>
        </form>
      </div>
    )
  }

  return (
    <div className={`app ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
      <div className="left-shell">
        <nav className="icon-rail" aria-label="Primary">
          <button
            className={`rail-btn ${sidebarOpen && !moreOpen ? 'active' : ''}`}
            type="button"
            title="Documents"
            onClick={() => {
              setSidebarOpen(true)
              setMoreOpen(false)
            }}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="currentColor"
                d="M8 4h5l5 5v11a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zm5 1.5V9h3.5z"
              />
            </svg>
          </button>
          <button
            className={`rail-btn ${moreOpen ? 'active' : ''}`}
            type="button"
            title={`Account (${user.role})`}
            onClick={() => {
              setSidebarOpen(true)
              setMoreOpen((open) => !open)
              setUploadMenuOpen(false)
            }}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="currentColor"
                d="M19.14 12.94a7.43 7.43 0 0 0 .05-.94 7.43 7.43 0 0 0-.05-.94l2.03-1.58a.5.5 0 0 0 .12-.64l-1.92-3.32a.5.5 0 0 0-.6-.22l-2.39.96a7.2 7.2 0 0 0-1.63-.94l-.36-2.54A.5.5 0 0 0 13.9 1h-3.8a.5.5 0 0 0-.49.42l-.36 2.54c-.58.23-1.12.54-1.63.94l-2.39-.96a.5.5 0 0 0-.6.22L2.71 7.48a.5.5 0 0 0 .12.64l2.03 1.58a7.43 7.43 0 0 0-.05.94c0 .32.02.63.05.94L2.83 14.52a.5.5 0 0 0-.12.64l1.92 3.32a.5.5 0 0 0 .6.22l2.39-.96c.5.4 1.05.71 1.63.94l.36 2.54a.5.5 0 0 0 .49.42h3.8a.5.5 0 0 0 .49-.42l.36-2.54c.58-.23 1.12-.54 1.63-.94l2.39.96a.5.5 0 0 0 .6-.22l1.92-3.32a.5.5 0 0 0-.12-.64zM12 15.5A3.5 3.5 0 1 1 12 8.5a3.5 3.5 0 0 1 0 7z"
              />
            </svg>
          </button>
          <div className="rail-spacer" />
          <ThemeToggleButton />
          <button
            className="rail-btn"
            type="button"
            title="Focus search"
            onClick={() => {
              setSidebarOpen(true)
              document.getElementById('doc-search')?.focus()
            }}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="currentColor"
                d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zm0 2a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9zm7.1 9.3 3.1 3.1-1.4 1.4-3.1-3.1z"
              />
            </svg>
          </button>
          <button
            className="rail-btn"
            type="button"
            title={`Log out (${user.username})`}
            onClick={() => void onLogout()}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="currentColor"
                d="M10 4h8a2 2 0 0 1 2 2v3h-2V6h-8v12h8v-3h2v3a2 2 0 0 1-2 2h-8a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zm3 5h8v2h-5.6l1.3 1.3-1.4 1.4L11.6 12l3.7-3.7 1.4 1.4L15.4 11H21v2h-8z"
              />
            </svg>
          </button>
        </nav>

        {sidebarOpen && (
          <aside className="docs-sidebar">
            <div className="brand-row">
              <div className="brand-lockup">
                <img className="brand-logo" src="/logo.png" alt="" />
                <span className="brand-name">Verbatim</span>
                <span className="brand-ai">AI</span>
              </div>
              <button
                className="collapse-btn"
                type="button"
                aria-label="Collapse sidebar"
                onClick={() => setSidebarOpen(false)}
              >
                ‹
              </button>
            </div>

            {can(user, 'upload') || can(user, 'speech') ? (
              <div className="upload-wrap">
                <button
                  className="upload-btn"
                  type="button"
                  disabled={Boolean(busy)}
                  onClick={() => {
                    setUploadMenuOpen((open) => !open)
                    setMoreOpen(false)
                  }}
                >
                  <span aria-hidden="true">+</span>
                  {busy === 'pdf' || busy === 'whisper' || busy === 'meeting'
                    ? 'Uploading…'
                    : 'Upload Documents'}
                </button>
                {uploadMenuOpen && (
                  <div className="action-panel upload-menu">
                    {can(user, 'upload') && (
                      <button
                        type="button"
                        disabled={Boolean(busy)}
                        onClick={() => pdfInputRef.current?.click()}
                      >
                        PDF
                      </button>
                    )}
                    {can(user, 'speech') && (
                      <button
                        type="button"
                        disabled={Boolean(busy)}
                        onClick={() => audioInputRef.current?.click()}
                      >
                        Audio
                      </button>
                    )}
                    {can(user, 'upload') && (
                      <button
                        type="button"
                        disabled={Boolean(busy)}
                        onClick={() => meetingInputRef.current?.click()}
                      >
                        Meeting JSON
                      </button>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <p className="role-note">Read-only access · ask and browse sources</p>
            )}

            {moreOpen && (
              <div className="action-panel more-panel">
                <div className="account-user">
                  {user.username} · {user.role}
                </div>
                <button type="button" onClick={onToggleTheme}>
                  {theme === 'dark' ? 'Use light mode' : 'Use dark mode'}
                </button>
                {can(user, 'corpora') ? (
                  <>
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        void runAction('ami', async () => {
                          await loadAmi()
                        })
                      }
                    >
                      {busy === 'ami' ? 'Loading AMI…' : 'Load AMI ES2004a'}
                    </button>
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        void runAction('enterprise', async () => {
                          await loadEnterprise()
                        })
                      }
                    >
                      {busy === 'enterprise' ? 'Loading…' : 'Load EnterpriseRAG slice'}
                    </button>
                  </>
                ) : (
                  <p className="role-note">Corpora actions require admin</p>
                )}
                {can(user, 'speech') && (
                  <button
                    type="button"
                    disabled={Boolean(busy)}
                    title={
                      status?.torch_blocked
                        ? 'Local pyannote blocked; will use Whisper/energy fallback'
                        : 'Run speaker diarization'
                    }
                    onClick={() => diarizeInputRef.current?.click()}
                  >
                    {busy === 'diarize' ? 'Diarizing…' : 'Diarize audio'}
                  </button>
                )}
              </div>
            )}

            <div className="search-wrap">
              <svg className="search-icon" viewBox="0 0 24 24" aria-hidden="true">
                <path
                  fill="currentColor"
                  d="M10.5 4a6.5 6.5 0 1 1 0 13 6.5 6.5 0 0 1 0-13zm0 2a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9zm7.1 9.3 3.1 3.1-1.4 1.4-3.1-3.1z"
                />
              </svg>
              <input
                id="doc-search"
                className="side-search"
                value={docQuery}
                onChange={(event) => setDocQuery(event.target.value)}
                placeholder="Search"
              />
            </div>

            <div className="indexed-label">Indexed Documents</div>

            <div className="doc-scroll">
              {filteredGroups.map(([group, docs]) => {
                const collapsed = Boolean(collapsedGroups[group])
                return (
                  <div key={group} className="doc-group">
                    <button
                      className="group-toggle"
                      type="button"
                      onClick={() => toggleGroup(group)}
                    >
                      <span className={`chevron ${collapsed ? '' : 'open'}`}>›</span>
                      {group}
                    </button>
                    {!collapsed &&
                      docs.map((doc) => (
                        <div
                          className={`doc-row ${selectedDocId === doc.id ? 'selected' : ''}`}
                          key={doc.id}
                          onClick={() => setSelectedDocId(doc.id)}
                        >
                          <DocIcon sourceType={doc.source_type} />
                          <div className="doc-copy">
                            <div className="doc-title">{doc.title}</div>
                            <div className="doc-sub">{doc.subtitle}</div>
                          </div>
                          <button
                            className={`toggle ${doc.enabled ? 'on' : ''}`}
                            type="button"
                            aria-pressed={doc.enabled}
                            aria-label={`Toggle ${doc.title}`}
                            onClick={(event) => {
                              event.stopPropagation()
                              toggleDoc(doc.id)
                            }}
                          >
                            <span />
                          </button>
                        </div>
                      ))}
                  </div>
                )
              })}
            </div>

            <div className="side-footer">
              <div className="status-pills">
                <span className="pill">{user.role}</span>
                <span className="pill">{status?.mode ?? '…'}</span>
                <span className="pill">Speech {status?.speech ?? '…'}</span>
                <span className={`pill ${status?.langsmith.enabled ? 'ok' : ''}`}>
                  LangSmith {status?.langsmith.enabled ? 'on' : 'off'}
                </span>
              </div>
            </div>
          </aside>
        )}
      </div>

      <input
        ref={pdfInputRef}
        className="file-input"
        type="file"
        accept=".pdf,application/pdf"
        onChange={(event) => {
          void onPdfSelected(event.target.files?.[0])
          event.target.value = ''
        }}
      />
      <input
        ref={audioInputRef}
        className="file-input"
        type="file"
        accept="audio/*,.wav,.mp3,.m4a,.webm,.ogg,.flac,.mpeg,.mpga"
        onChange={(event) => {
          void onAudioSelected(event.target.files?.[0])
          event.target.value = ''
        }}
      />
      <input
        ref={meetingInputRef}
        className="file-input"
        type="file"
        accept=".json,application/json"
        onChange={(event) => {
          void onMeetingSelected(event.target.files?.[0])
          event.target.value = ''
        }}
      />
      <input
        ref={diarizeInputRef}
        className="file-input"
        type="file"
        onChange={(event) => {
          void onDiarizeSelected(event.target.files?.[0])
          event.target.value = ''
        }}
      />

      <main className="panel workspace">
        <form className="workspace-top" onSubmit={onAsk}>
          <div className="ask-row">
            <input
              className="ask-input"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask a question grounded in your sources"
            />
            <button className="send-btn" type="submit" disabled={loading}>
              {loading ? 'Searching…' : 'Ask'}
            </button>
          </div>
        </form>

        {(diarizationNote || busy) && (
          <div className="notice">
            {busy ? busyLabel(busy) : diarizationNote}
          </div>
        )}

        {result && (
          <div className="trace">
            <button
              className="trace-head"
              type="button"
              onClick={() => setTraceOpen((open) => !open)}
            >
              <span>LangGraph Execution Trace</span>
              <span className={`chevron ${traceOpen ? 'open' : ''}`}>›</span>
            </button>
            {traceOpen && (
              <div className="trace-steps">
                {result.trace.map((step, index) => (
                  <div key={step.id} style={{ display: 'contents' }}>
                    {index > 0 && <span className="arrow">→</span>}
                    <span
                      className={`step ${step.status}`}
                      title={`${step.detail} · ${step.ms} ms`}
                    >
                      {step.label}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="answer-pane">
          {error && <p className="error">{error}</p>}
          {!result && !error && (
            <p className="empty">
              Ask a question, or upload documents from the left sidebar.
            </p>
          )}
          {result && (
            <div className="answer-card">
              <div className="answer-meta">
                {(() => {
                  const status =
                    result.answer.status ??
                    (result.answer.abstained ? 'not_in_sources' : 'answered')
                  if (status === 'answered') {
                    return <span className="pill ok">Cited answer</span>
                  }
                  if (status === 'insufficient_evidence') {
                    return <span className="pill warn">Insufficient evidence</span>
                  }
                  return <span className="pill warn">Abstained</span>
                })()}
                {result.errors.length > 0 && (
                  <span className="pill warn">{result.errors.length} check issue(s)</span>
                )}
              </div>
              <p className="answer-question">{result.question}</p>
              {result.answer.status === 'not_in_sources' ||
              (result.answer.abstained &&
                !result.answer.markdown?.trim() &&
                result.answer.sentences.length === 0) ? (
                <p className="sentence abstain-msg">{result.answer.message}</p>
              ) : (
                <>
                  <h3 className="answer-heading">Answer</h3>
                  <div className="answer-synth">
                    <Markdown
                      components={{
                        p: ({ children }) => (
                          <p className="synth-p">
                            {injectCitePills(
                              children,
                              result.sources,
                              result.answer.sentences,
                              selectedChunkId,
                              (chunkId) => {
                                setSelectedChunkId(chunkId)
                                setViewerOpen(true)
                              },
                            )}
                          </p>
                        ),
                        ul: ({ children }) => <ul className="synth-list">{children}</ul>,
                        li: ({ children }) => (
                          <li className="synth-item">
                            {injectCitePills(
                              children,
                              result.sources,
                              result.answer.sentences,
                              selectedChunkId,
                              (chunkId) => {
                                setSelectedChunkId(chunkId)
                                setViewerOpen(true)
                              },
                            )}
                          </li>
                        ),
                        strong: ({ children }) => <strong>{children}</strong>,
                      }}
                    >
                      {result.answer.markdown?.trim() ||
                        result.answer.sentences
                          .map((sentence, index) => `- ${sentence.text} [${index + 1}]`)
                          .join('\n')}
                    </Markdown>
                  </div>

                  {result.answer.sentences.length > 0 && (
                    <div className="claims-panel">
                      <button
                        type="button"
                        className="claims-toggle"
                        aria-expanded={claimsOpen}
                        onClick={() => setClaimsOpen((open) => !open)}
                      >
                        <span aria-hidden="true">{claimsOpen ? '▾' : '▸'}</span>
                        {result.answer.status === 'insufficient_evidence'
                          ? `${result.answer.sentences.length} Partial Context Matches`
                          : `${result.answer.sentences.length} Verified Claims`}
                      </button>
                      {claimsOpen && (
                        <div className="answer-body claims-body">
                          {result.answer.sentences.map((sentence, index) => {
                            const marker = index + 1
                            return (
                              <p
                                className="sentence"
                                key={`${sentence.chunk_id}-${index}`}
                              >
                                {sentence.text}
                                <button
                                  className={`cite ${selectedChunkId === sentence.chunk_id ? 'selected' : ''}`}
                                  type="button"
                                  onClick={() => {
                                    setSelectedChunkId(sentence.chunk_id)
                                    setViewerOpen(true)
                                  }}
                                >
                                  [{marker}]
                                </button>
                              </p>
                            )
                          })}
                        </div>
                      )}
                    </div>
                  )}

                  {result.sources.length > 0 && (
                    <div className="answer-sources">
                      <h3 className="answer-heading">Citations</h3>
                      <ol className="cite-list">
                        {result.sources.map((source) => (
                          <li key={source.chunk_id}>
                            <button
                              type="button"
                              className={`cite-row ${selectedChunkId === source.chunk_id ? 'selected' : ''}`}
                              onClick={() => {
                                setSelectedChunkId(source.chunk_id)
                                setViewerOpen(true)
                              }}
                            >
                              <span className="cite-index">[{source.index}]</span>
                              <span className="cite-label">
                                {sourceDisplayLabel(source)}
                              </span>
                              <span className="cite-type">{source.source_type}</span>
                            </button>
                          </li>
                        ))}
                      </ol>
                    </div>
                  )}
                </>
              )}
              {result.errors.length > 0 && (
                <p className="error">{result.errors.join(' · ')}</p>
              )}
            </div>
          )}
        </div>

        <form className="followup" onSubmit={onFollowup}>
          <input
            className="followup-input"
            value={followup}
            onChange={(event) => setFollowup(event.target.value)}
            placeholder="Ask a follow-up…"
          />
          <button className="send-btn" type="submit" disabled={loading}>
            Send
          </button>
        </form>
      </main>

      <aside className={`panel viewer ${viewerOpen ? 'open-mobile' : ''}`}>
        <div className="viewer-header">
          <div>
            <h2>{viewerHeading(selectedSource, pdfPage)}</h2>
            <p>
              {pdfPage
                ? `Page ${pdfPage.page} of ${pdfPage.page_count}`
                : selectedSource?.chunk_id ?? 'Select a citation to inspect the source'}
            </p>
          </div>
          <button
            className="ghost-icon"
            type="button"
            aria-label="Close source"
            onClick={() => setViewerOpen(false)}
          >
            ✕
          </button>
        </div>
        <div className="viewer-body">
          {pdfPage ? (
            <div className="source-sheet">
              <div className="source-meta">
                <div className="page-nav">
                  <button
                    type="button"
                    className="ghost-icon"
                    disabled={pdfPage.page <= 1}
                    onClick={() => {
                      void fetchPdfPage(pdfPage.file_id, pdfPage.page - 1).then(setPdfPage)
                    }}
                  >
                    ‹
                  </button>
                  <span>
                    Page {pdfPage.page} of {pdfPage.page_count}
                  </span>
                  <button
                    type="button"
                    className="ghost-icon"
                    disabled={pdfPage.page >= pdfPage.page_count}
                    onClick={() => {
                      void fetchPdfPage(pdfPage.file_id, pdfPage.page + 1).then(setPdfPage)
                    }}
                  >
                    ›
                  </button>
                </div>
                {selectedSource && (
                  <div className="relevance">
                    Rerank Relevance: {selectedSource.relevance.toFixed(0)}%
                  </div>
                )}
              </div>
              <pre className="page-text">{pdfPage.text || '(empty page)'}</pre>
              {selectedSource && (
                <p className="highlight chunk-excerpt">{selectedSource.text}</p>
              )}
            </div>
          ) : selectedSource ? (
            <div className="source-sheet">
              <div className="source-meta">
                <span className="source-label">Cited passage</span>
                <div className="relevance">
                  Rerank Relevance: {selectedSource.relevance.toFixed(0)}%
                </div>
              </div>
              <p className="highlight">{selectedSource.text}</p>
            </div>
          ) : (
            <div className="viewer-empty">
              Cited meeting turns, wiki sections, and PDF pages open here.
            </div>
          )}
        </div>
        {pdfPage && (
          <div className="viewer-footer">
            <div className="zoom-row">
              <button className="icon-btn" type="button" disabled>
                −
              </button>
              <button className="icon-btn" type="button" disabled>
                +
              </button>
            </div>
            <span>
              Page {pdfPage.page} of {pdfPage.page_count}
            </span>
          </div>
        )}
      </aside>
    </div>
  )
}
