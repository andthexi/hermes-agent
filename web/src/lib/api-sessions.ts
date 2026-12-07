import { createDashboardSessionMutations } from "./session-mutations";
import { appendSessionFilters, normalizeSessionQueryOptions, type SessionQueryOptions } from "./api-session-query";
import type { ConditionalGet } from "./api-conditional";

export interface SessionStoreStats {
  total: number;
  active_store: number;
  archived: number;
  messages: number;
  by_source: Record<string, number>;
}

export interface SessionImportResponse {
  ok: boolean;
  imported: number;
  skipped: number;
  detached: number;
  imported_ids: string[];
  skipped_ids: string[];
  errors: Array<Record<string, unknown>>;
}

export interface SessionInfo {
  id: string;
  source: string | null;
  model: string | null;
  title: string | null;
  started_at: number;
  ended_at: number | null;
  last_active: number;
  is_active: boolean;
  message_count: number;
  tool_call_count: number;
  input_tokens: number;
  output_tokens: number;
  preview: string | null;
  parent_session_id?: string | null;
  /** Owning profile stamped by the list/detail endpoints (the store the row
   * was read from). Absent on search-endpoint rows, which carry no stamp. */
  profile?: string;
}

export interface SessionLatestDescendantResponse {
  requested_session_id: string;
  session_id: string;
  path: string[];
  changed: boolean;
}

export interface PaginatedSessions {
  sessions: SessionInfo[];
  total: number;
  limit: number;
  offset: number;
}

export interface SessionMessage {
  role: "user" | "assistant" | "system" | "tool";
  content: string | null;
  tool_calls?: Array<{
    id: string;
    function: { name: string; arguments: string };
  }>;
  tool_name?: string;
  tool_call_id?: string;
  timestamp?: number;
}

export interface SessionMessagesResponse {
  session_id: string;
  messages: SessionMessage[];
  pagination?: {
    limit: number;
    offset: number;
    order: "latest" | "oldest";
    returned: number;
  };
}

export interface SessionSearchResult extends SessionInfo {
  session_id: string;
  snippet: string;
  role: string | null;
  session_started: number | null;
  lineage_root?: string;
}

export interface SessionSearchResponse {
  results: SessionSearchResult[];
}

type FetchJson = <T>(
  url: string,
  init?: RequestInit,
  options?: { allowUnauthorized?: boolean },
) => Promise<T>;
type AppendProfileParam = (url: string, profile?: string) => string;

export function createSessionApi(
  fetchJSON: FetchJson,
  appendProfileParam: AppendProfileParam,
  getManagementProfile: () => string,
  conditionalGet: ConditionalGet,
) {
  const mutateSessionHttp = createDashboardSessionMutations(fetchJSON);

  return {
    getSessions: (
      limit = 20,
      offset = 0,
      profileOrOptions: string | SessionQueryOptions = getManagementProfile(),
      order: "created" | "recent" = "created",
    ) => {
      const options = normalizeSessionQueryOptions(profileOrOptions, order, getManagementProfile());
      return conditionalGet.get<PaginatedSessions>(
        appendSessionFilters(
          `/api/sessions?limit=${limit}&offset=${offset}&order=${options.order ?? order}`,
          options,
        ),
      );
    },
    getSessionMessages: (
      id: string,
      profile = getManagementProfile(),
    ) =>
      fetchJSON<SessionMessagesResponse>(
        appendProfileParam(
          `/api/sessions/${encodeURIComponent(id)}/messages?limit=500&order=latest`,
          profile,
        ),
      ),
    getSessionDetail: (id: string, profile = getManagementProfile()) =>
      fetchJSON<SessionInfo>(
        appendProfileParam(`/api/sessions/${encodeURIComponent(id)}`, profile),
      ),
    getSessionLatestDescendant: (
      id: string,
      profile = getManagementProfile(),
    ) =>
      fetchJSON<SessionLatestDescendantResponse>(
        appendProfileParam(
          `/api/sessions/${encodeURIComponent(id)}/latest-descendant`,
          profile,
        ),
      ),
    deleteSession: (id: string, profile = getManagementProfile()) =>
      mutateSessionHttp<{ ok: boolean }>(id, "DELETE", {}, profile),
    getEmptySessionsCount: (profile = getManagementProfile()) =>
      fetchJSON<{ count: number }>(
        appendProfileParam("/api/sessions/empty/count", profile),
      ),
    deleteEmptySessions: (profile = getManagementProfile()) =>
      fetchJSON<{ ok: boolean; deleted: number }>(
        appendProfileParam("/api/sessions/empty", profile),
        {
          method: "DELETE",
        },
      ),
    bulkDeleteSessions: (ids: string[], profile = getManagementProfile()) =>
      fetchJSON<{ ok: boolean; deleted: number; skipped_active?: string[] }>(
        "/api/sessions/bulk-delete",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ids, profile: profile || undefined }),
        },
      ),
    renameSession: (
      id: string,
      title: string,
      profile = getManagementProfile(),
    ) =>
      mutateSessionHttp<{ ok: boolean; title: string }>(
        id,
        "PATCH",
        { title },
        profile,
      ),
    getSessionStats: (profile = getManagementProfile()) =>
      fetchJSON<SessionStoreStats>(
        appendProfileParam("/api/sessions/stats", profile),
      ),
    exportSessionUrl: (id: string, profile = getManagementProfile()) =>
      appendProfileParam(
        `/api/sessions/${encodeURIComponent(id)}/export`,
        profile,
      ),
    importSessions: (
      sessions: Array<Record<string, unknown>>,
      profile = getManagementProfile(),
    ) => {
      const id = sessions[0]?.id;
      if (typeof id !== "string" || !id)
        return Promise.reject(new Error("session id is required"));
      return mutateSessionHttp<SessionImportResponse>(
        id,
        "POST",
        { sessions },
        profile,
      );
    },
    pruneSessions: (
      older_than_days: number,
      source?: string,
      profile = getManagementProfile(),
    ) =>
      fetchJSON<{ ok: boolean; removed: number; skipped_open: number }>(
        "/api/sessions/prune",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            older_than_days,
            source,
            profile: profile || undefined,
          }),
        },
      ),
    searchSessions: (
      q: string,
      profileOrOptions: string | SessionQueryOptions = getManagementProfile(),
    ) => {
      const options = normalizeSessionQueryOptions(profileOrOptions, "created", getManagementProfile());
      return fetchJSON<SessionSearchResponse>(
        appendSessionFilters(
          `/api/sessions/search?q=${encodeURIComponent(q)}`,
          options,
        ),
      );
    },
  };
}
