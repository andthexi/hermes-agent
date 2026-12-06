import { createContext, type RefObject } from 'react'

import { type ProfileScope, saveHermesConfig } from '@/hermes'
import type { HermesConfigRecord } from '@/types/hermes'

import { diffConfig, explicitConfigPatch } from './helpers'

/** Normal writes and personality removals are distinct, not two meanings of a string array. */
export interface ConfigDraftEdit {
  paths?: Iterable<string>
  personalities?: readonly (readonly string[])[]
  removed?: readonly (readonly string[])[]
}

/** An entry the user removed (Delete), stamped with the draft version that removed it. */
export interface DraftRemoval {
  path: readonly string[]
  version: number
}

export interface ConfigSettingsDraft {
  config: HermesConfigRecord
  baseline: HermesConfigRecord
  writeScope: ProfileScope | undefined
  version: number
  savedVersion: number
  /** Normal escaped dotted paths, stamped so an in-flight save cannot clear a newer edit. */
  editedPaths: Map<string, number[]>
  /** Personality entry writes use literal segments, never the general dotted-path parser. */
  personalityEdits: DraftRemoval[]
  /** Explicit removals not yet saved. An import that omits a block leaves it on disk. */
  removals: DraftRemoval[]
  queue: Promise<void>
}

/** The owner route retains one editor draft when its presentation changes. */
export const ConfigSettingsDraftContext = createContext<RefObject<ConfigSettingsDraft | null> | null>(null)

/** The entry at *path* in *config*, read by segment (a name like `constructor` is data). */
function entryAt(config: HermesConfigRecord, path: readonly string[]): { value: unknown } | undefined {
  let node: unknown = config

  for (const key of path) {
    if (typeof node !== 'object' || node === null || !Object.prototype.hasOwnProperty.call(node, key)) {
      return undefined
    }

    node = (node as Record<string, unknown>)[key]
  }

  return { value: node }
}

/** *patch* with *value* at *path*, copying each object on the way. */
function withEntry(patch: HermesConfigRecord, path: readonly string[], value: unknown): HermesConfigRecord {
  const [key, ...rest] = path
  const child = Object.prototype.hasOwnProperty.call(patch, key) ? patch[key] : undefined
  const nested = typeof child === 'object' && child !== null && !Array.isArray(child) ? child : {}

  return { ...patch, [key]: rest.length === 0 ? value : withEntry(nested as HermesConfigRecord, rest, value) }
}

function assertPersonalityPath(path: readonly string[]): void {
  const root = path.length === 2 && path[0] === 'personalities'
  const agent = path.length === 3 && path[0] === 'agent' && path[1] === 'personalities'

  if ((!root && !agent) || !path[path.length - 1]) {
    throw new Error('Expected a personality entry path')
  }
}

/** Record intent before queuing; segment paths are allowed only for personality entries. */
export function recordDraftEdit(pending: ConfigSettingsDraft, edit: ConfigDraftEdit): number {
  const personalities = edit.personalities ?? []
  const removed = edit.removed ?? []
  for (const path of [...personalities, ...removed]) {
    assertPersonalityPath(path)
  }
  const version = pending.version + 1

  for (const path of edit.paths ?? []) {
    pending.editedPaths.set(path, [...(pending.editedPaths.get(path) ?? []), version])
  }
  pending.personalityEdits.push(...personalities.map(path => ({ path, version })))
  pending.removals.push(...removed.map(path => ({ path, version })))
  pending.version = version

  return version
}

function personalityPatch(
  pending: ConfigSettingsDraft, v: number, snapshot: HermesConfigRecord, patch: HermesConfigRecord
): HermesConfigRecord {
  return pending.personalityEdits.filter(edit => edit.version <= v).reduce((next, { path }) => {
    assertPersonalityPath(path)
    const entry = entryAt(snapshot, path)

    if (!entry) {
      return next
    }

    const before = entryAt(pending.baseline, path)
    const changed = diffConfig({ value: before?.value }, { value: entry.value })

    return Object.prototype.hasOwnProperty.call(changed, 'value') ? withEntry(next, path, changed.value) : next
  }, patch)
}

/** Write draft version *v* (*snapshot*) and advance the baseline; returns the patch it sent and
 *  throws (draft untouched, so the next save retries) when the backend refuses.
 *
 *  The backend merges the patch over the file, so a removal travels as `unset`, which it applies
 *  BEFORE the merge: every removal the user made up to *v*. An entry *snapshot* holds again (a
 *  Delete, then a new one under the same name) goes in whole, so it replaces the deleted one
 *  instead of a diff merged over its old fields. The baseline is not consulted: after an import
 *  that left a block out, the file can hold entries the baseline lacks, and unsetting a missing
 *  key is a no-op. Stamping removals by version keeps a delete, re-create, delete queued behind a
 *  slow save from losing its last removal. */
export async function saveDraftSnapshot(
  pending: ConfigSettingsDraft,
  v: number,
  snapshot: HermesConfigRecord,
  failedMessage: string
): Promise<HermesConfigRecord> {
  const asked = pending.removals.filter(removal => removal.version <= v)
  asked.forEach(removal => assertPersonalityPath(removal.path))
  const unset = [...new Map(asked.map(removal => [JSON.stringify(removal.path), [...removal.path]])).values()]
  const paths = [...pending.editedPaths].filter(([, versions]) => versions.some(version => version <= v)).map(([path]) => path)

  const patch = unset.reduce(
    (next, path) => {
      const recreated = entryAt(snapshot, path)

      return recreated ? withEntry(next, path, recreated.value) : next
    },
    personalityPatch(pending, v, snapshot, explicitConfigPatch(snapshot, paths))
  )

  const result = await saveHermesConfig(patch, pending.writeScope, { unset })

  if (!result.ok) {
    throw new Error(failedMessage)
  }

  // Advance the personality diff baseline, but keep newer versioned intent and the live draft.
  // A reread may include defaults or out-of-band edits; it must not replace queued snapshots.
  pending.baseline = snapshot
  pending.savedVersion = v
  pending.removals = pending.removals.filter(removal => removal.version > v)
  pending.personalityEdits = pending.personalityEdits.filter(edit => edit.version > v)
  for (const [path, versions] of pending.editedPaths) {
    const later = versions.filter(version => version > v)
    if (later.length > 0) {
      pending.editedPaths.set(path, later)
    } else {
      pending.editedPaths.delete(path)
    }
  }

  return patch
}
