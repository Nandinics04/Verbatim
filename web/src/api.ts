import type {
  AskResponse,
  AuthUser,
  DocumentItem,
  EngineStatus,
  LoginResponse,
  PdfPage,
} from './types'

const TOKEN_KEY = 'verbatim_token'
const USER_KEY = 'verbatim_user'

type AuthListener = () => void
const authListeners = new Set<AuthListener>()

export function onAuthChange(listener: AuthListener) {
  authListeners.add(listener)
  return () => authListeners.delete(listener)
}

function notifyAuthChange() {
  authListeners.forEach((listener) => listener())
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function getStoredUser(): AuthUser | null {
  const raw = localStorage.getItem(USER_KEY)
  if (!raw) return null
  try {
    return JSON.parse(raw) as AuthUser
  } catch {
    return null
  }
}

export function setSession(token: string | null, user: AuthUser | null) {
  if (token) localStorage.setItem(TOKEN_KEY, token)
  else localStorage.removeItem(TOKEN_KEY)
  if (user) localStorage.setItem(USER_KEY, JSON.stringify(user))
  else localStorage.removeItem(USER_KEY)
  notifyAuthChange()
}

export function clearSession() {
  setSession(null, null)
}

export function can(user: AuthUser | null, permission: string): boolean {
  return Boolean(user?.permissions?.includes(permission))
}

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  auth = true,
): Promise<T> {
  const headers = new Headers(init.headers)
  if (auth) {
    const token = getToken()
    if (token) headers.set('Authorization', `Bearer ${token}`)
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const response = await fetch(path, { ...init, headers })
  if ((response.status === 401 || response.status === 403) && auth) {
    if (response.status === 401) clearSession()
  }
  if (!response.ok) {
    let detail = `${response.status}`
    try {
      const data = await response.json()
      detail = data.detail ?? detail
    } catch {
      /* ignore */
    }
    throw new ApiError(
      response.status,
      typeof detail === 'string' ? detail : JSON.stringify(detail),
    )
  }
  return response.json() as Promise<T>
}

export async function fetchHealth(): Promise<EngineStatus & { status: string }> {
  return request('/api/health', {}, false)
}

export async function login(
  username: string,
  password: string,
): Promise<LoginResponse> {
  const data = await request<LoginResponse>(
    '/api/auth/login',
    {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    },
    false,
  )
  setSession(data.token, data.user)
  return data
}

export async function fetchMe(): Promise<{ user: AuthUser; status: EngineStatus }> {
  const data = await request<{ user: AuthUser; status: EngineStatus }>('/api/auth/me')
  setSession(getToken(), data.user)
  return data
}

export async function logout(): Promise<void> {
  try {
    await request('/api/auth/logout', { method: 'POST' })
  } finally {
    clearSession()
  }
}

export async function fetchDocuments(): Promise<DocumentItem[]> {
  const data = await request<{ documents: DocumentItem[] }>('/api/documents')
  return data.documents
}

export async function askQuestion(
  question: string,
  enabledDocIds: string[] | null,
): Promise<AskResponse> {
  return request('/api/ask', {
    method: 'POST',
    body: JSON.stringify({
      question,
      // null/omit = search all loaded sources; [] = nothing enabled.
      ...(enabledDocIds === null ? {} : { enabled_doc_ids: enabledDocIds }),
    }),
  })
}

export async function uploadPdf(file: File): Promise<{ document: DocumentItem; chunks: number }> {
  const body = new FormData()
  body.append('file', file)
  return request('/api/upload/pdf', { method: 'POST', body })
}

export async function fetchPdfPage(fileId: string, page: number): Promise<PdfPage> {
  return request(`/api/pdf/${fileId}/page/${page}`)
}

export async function loadAmi(): Promise<{ document: DocumentItem; turns: number; chunks: number }> {
  return request('/api/corpora/ami', { method: 'POST' })
}

export async function loadEnterprise(): Promise<{
  documents: number
  chunks: number
  question: Record<string, unknown>
}> {
  return request('/api/corpora/enterprise', { method: 'POST' })
}

export async function transcribeAudio(file: File): Promise<{
  document: DocumentItem
  turns: Array<Record<string, unknown>>
  chunks: number
}> {
  const body = new FormData()
  body.append('file', file, file.name || 'recording.wav')
  return request('/api/speech/transcribe', { method: 'POST', body })
}

export async function uploadMeetingJson(file: File): Promise<{
  document: DocumentItem
  turns: number
  chunks: number
}> {
  const body = new FormData()
  body.append('file', file)
  return request('/api/upload/meeting', { method: 'POST', body })
}

export async function diarizeAudio(file: File): Promise<{
  segments: Array<{ start_ms: number; end_ms: number; speaker: string; text?: string }>
  engine: string
  warning?: string | null
  torch_blocked?: boolean
}> {
  const body = new FormData()
  body.append('file', file)
  return request('/api/speech/diarize', { method: 'POST', body })
}
