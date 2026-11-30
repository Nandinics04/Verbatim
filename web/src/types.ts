export type DocumentItem = {
  id: string
  title: string
  group: string
  source_type: string
  subtitle: string
  enabled: boolean
  file_name?: string
  page_count?: number
}

export type TraceStep = {
  id: string
  label: string
  status: string
  ms: number
  detail: string
}

export type CitedSentence = {
  text: string
  chunk_id: string
  citation: Record<string, unknown>
}

export type AnswerStatus =
  | 'answered'
  | 'insufficient_evidence'
  | 'not_in_sources'

export type CitedAnswer = {
  abstained: boolean
  message: string
  sentences: CitedSentence[]
  /** Cohesive Markdown with inline [n] citations. */
  markdown?: string
  status?: AnswerStatus
}

export type SourceHit = {
  index: number
  chunk_id: string
  text: string
  source_type: string
  unit: string
  citation: Record<string, unknown>
  relevance: number
}

export type LangSmithStatus = {
  enabled: boolean
  project?: string
  error?: string
}

export type EngineStatus = {
  mode: string
  langsmith: LangSmithStatus
  chunk_count: number
  document_count: number
  load_error?: string | null
  torch_blocked?: boolean
  speech?: string
  diarization?: string
}

export type AskResponse = {
  question: string
  answer: CitedAnswer
  chosen_ids: string[]
  errors: string[]
  trace: TraceStep[]
  sources: SourceHit[]
  mode?: string
  langsmith?: LangSmithStatus
}

export type PdfPage = {
  file_id: string
  page: number
  page_count: number
  text: string
}

export type Role = 'admin' | 'user' | 'viewer'

export type AuthUser = {
  username: string
  role: Role
  permissions: string[]
  token_id?: string | null
}

export type LoginResponse = {
  token: string
  token_type: string
  expires_in: number
  user: AuthUser
}
