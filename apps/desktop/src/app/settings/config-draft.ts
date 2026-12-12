import { createContext, type RefObject } from 'react'

import { type ProfileScope, saveHermesConfig } from '@/hermes'
import type { HermesConfigRecord } from '@/types/hermes'

import { diffConfig, explicitConfigPatch, mergeConfigPatch } from './helpers'

/** Normal dotted-path writes and personality entry edits use distinct paths. */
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
  /** Normal escaped dotted paths, stamped so an in-flight save cannot clear newer intent. */
  editedPaths: Map<string, number[]>
  /** Personality entry writes use literal segments, never the general dotted-path parser. */
  personalityEdits: DraftRemoval[]
  /** Explicit removals not yet saved. An import that omits a block leaves it on disk. */
  removals: DraftRemoval[]
  /** Keys owned by backend-specific picker writes. */
  ownedKeys: string[]
  /** Number of owned-key writes in flight for each key. */
  ownedIntent: Record<string, { value: unknown; open: number }>
  queue: Promise<void>
}

export function sameConfigValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

export function isOwnedPath(ownedKeys: readonly string[], path: readonly string[]): boolean {
  const dotted = path.join('.')
  return ownedKeys.some(key => dotted === key || dotted.startsWith(`${key}.`))
}

function assertPersonalityPath(path: readonly string[]): void {
  const root = path.length === 2 && path[0] === 'personalities'
  const agent = path.length === 3 && path[0] === 'agent' && path[1] === 'personalities'
  if ((!root && !agent) || !path[path.length - 1]) {
    throw new Error('Expected a personality entry path')
  }
}

export function withOwnedFrom(
  config: HermesConfigRecord,
  source: HermesConfigRecord,
  ownedKeys: readonly string[]
): HermesConfigRecord {
  return ownedKeys.reduce((next, key) => {
    const path = key.split('.')
    const entry = entryAt(source, path)
    return entry ? withEntry(next, path, entry.value) : withoutEntry(next, path)
  }, config)
}

export function importedOwnedWrites(
  pending: ConfigSettingsDraft,
  imported: HermesConfigRecord
): Record<string, unknown> {
  return Object.fromEntries(
    pending.ownedKeys.flatMap(key => {
      const entry = entryAt(imported, key.split('.'))
      if (!entry) {
        return []
      }
      const value = entry.value ?? null
      const queued = key in pending.ownedIntent
      const page = entryAt(pending.config, key.split('.'))?.value ?? null
      return queued || !sameConfigValue(value, page) ? [[key, value]] : []
    })
  )
}

export function withWritten(config: HermesConfigRecord, written: Record<string, unknown>): HermesConfigRecord {
  return Object.entries(written).reduce(
    (next, [key, value]) => value === null || value === undefined
      ? withoutEntry(next, key.split('.'))
      : withEntry(next, key.split('.'), value),
    config
  )
}

export function newConfigDraft(config: HermesConfigRecord, writeScope: ProfileScope | undefined): ConfigSettingsDraft {
  return {
    config,
    baseline: config,
    writeScope,
    version: 0,
    savedVersion: 0,
    editedPaths: new Map(),
    personalityEdits: [],
    removals: [],
    ownedKeys: [],
    ownedIntent: {},
    queue: Promise.resolve()
  }
}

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

export const ConfigSettingsDraftContext = createContext<RefObject<ConfigSettingsDraft | null> | null>(null)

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

function withEntry(patch: HermesConfigRecord, path: readonly string[], value: unknown): HermesConfigRecord {
  const [key, ...rest] = path
  const child = Object.prototype.hasOwnProperty.call(patch, key) ? patch[key] : undefined
  const nested = typeof child === 'object' && child !== null && !Array.isArray(child) ? child : {}
  return { ...patch, [key]: rest.length === 0 ? value : withEntry(nested as HermesConfigRecord, rest, value) }
}

function withoutEntry(patch: HermesConfigRecord, path: readonly string[]): HermesConfigRecord {
  const [key, ...rest] = path
  if (!Object.prototype.hasOwnProperty.call(patch, key)) {
    return patch
  }
  if (rest.length === 0) {
    const { [key]: _removed, ...kept } = patch
    return kept
  }
  const child = patch[key]
  return typeof child === 'object' && child !== null && !Array.isArray(child)
    ? { ...patch, [key]: withoutEntry(child as HermesConfigRecord, rest) }
    : patch
}

export async function saveDraftSnapshot(
  pending: ConfigSettingsDraft,
  v: number,
  snapshot: HermesConfigRecord,
  failedMessage: string
): Promise<HermesConfigRecord> {
  const asked = pending.removals.filter(
    removal => removal.version <= v && !isOwnedPath(pending.ownedKeys, removal.path)
  )
  asked.forEach(removal => assertPersonalityPath(removal.path))
  const unset = [...new Map(asked.map(removal => [JSON.stringify(removal.path), [...removal.path]])).values()]
  const paths = [...pending.editedPaths]
    .filter(([, versions]) => versions.some(version => version <= v))
    .map(([path]) => path)
  const plain = withOwnedFrom(snapshot, pending.baseline, pending.ownedKeys)
  const directPaths = paths.filter(path => !path.startsWith('personalities.') && !path.startsWith('agent.personalities.'))
  const explicit = explicitConfigPatch(plain, directPaths)
  const personalityPatch = pending.personalityEdits.filter(edit => edit.version <= v).reduce((next, { path }) => {
    assertPersonalityPath(path)
    const entry = entryAt(snapshot, path)
    if (!entry) {
      return next
    }
    const before = entryAt(pending.baseline, path)
    const changed = diffConfig({ value: before?.value }, { value: entry.value })
    return Object.prototype.hasOwnProperty.call(changed, 'value') ? withEntry(next, path, changed.value) : next
  }, mergeConfigPatch(diffConfig(pending.baseline, plain), explicit))

  const patch = withOwnedFrom(unset.reduce(
    (next, path) => {
      const recreated = entryAt(plain, path)
      return recreated ? withEntry(next, path, recreated.value) : next
    },
    personalityPatch
  ), {}, pending.ownedKeys)

  const result = await saveHermesConfig(patch, pending.writeScope, { unset })
  if (!result.ok) {
    throw new Error(failedMessage)
  }

  pending.baseline = plain
  pending.savedVersion = v
  pending.removals = pending.removals.filter(
    removal => removal.version > v && !isOwnedPath(pending.ownedKeys, removal.path)
  )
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
