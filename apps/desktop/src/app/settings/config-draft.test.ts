import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { saveHermesConfig } from '@/hermes'

import { type ConfigSettingsDraft, recordDraftEdit, saveDraftSnapshot } from './config-draft'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  saveHermesConfig: vi.fn()
}))

const draft = (baseline: Record<string, unknown>, removals: ConfigSettingsDraft['removals']): ConfigSettingsDraft => ({
  config: baseline,
  baseline,
  writeScope: 'research',
  version: 2,
  savedVersion: 0,
  editedPaths: new Map(),
  personalityEdits: [],
  removals,
  ownedKeys: [],
  ownedIntent: {},
  queue: Promise.resolve()
})

beforeEach(() => vi.mocked(saveHermesConfig).mockReset().mockResolvedValue({ ok: true }))

describe('saveDraftSnapshot', () => {
  it('never sends a backend-owned key, whatever the snapshot holds for it', async () => {
    // A snapshot taken while a pick was in flight, or after one was refused, may hold any value.
    const pending = {
      ...draft({ stt: { provider: 'local', language: '' } }, [{ path: ['stt', 'provider'], version: 2 }]),
      ownedKeys: ['stt.provider']
    }

    await saveDraftSnapshot(pending, 2, { stt: { provider: 'groq', language: 'en' } }, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({ stt: { language: 'en' } }, 'research', { unset: [] })
    // The baseline keeps what the backend has for it.
    expect(pending.baseline).toEqual({ stt: { provider: 'local', language: 'en' } })
  })

  it('never sends owned keys through explicit paths or an edited ancestor', async () => {
    const pending = {
      ...draft({ stt: { provider: 'local', language: '' } }, []),
      ownedKeys: ['stt.provider']
    }
    const version = recordDraftEdit(pending, { paths: ['stt', 'stt.provider', 'stt.language'] })
    await saveDraftSnapshot(pending, version, { stt: { provider: 'groq', language: 'en' } }, 'failed')
    expect(saveHermesConfig).toHaveBeenCalledWith({ stt: { language: 'en' } }, 'research', { unset: [] })
    expect(pending.baseline).toEqual({ stt: { provider: 'local', language: 'en' } })
  })

  it('advances the baseline after deletion and replacement without restoring removed fields', async () => {
    const pending = draft({ personalities: { poet: { system_prompt: 'Old', tone: 'Stern' } } }, [])
    const version = recordDraftEdit(pending, { removed: [['personalities', 'poet']] })
    await saveDraftSnapshot(pending, version, { personalities: { poet: { system_prompt: 'New' } } }, 'failed')
    expect(pending.baseline).toEqual({ personalities: { poet: { system_prompt: 'New' } } })
    const removed = recordDraftEdit(pending, { removed: [['personalities', 'poet']] })
    await saveDraftSnapshot(pending, removed, {}, 'failed')
    expect(pending.baseline).toEqual({})
    const recreated = recordDraftEdit(pending, { personalities: [['personalities', 'poet']] })
    await saveDraftSnapshot(pending, recreated, { personalities: { poet: { system_prompt: 'New' } } }, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith({ personalities: { poet: { system_prompt: 'New' } } },
      'research', { unset: [] })
  })

  it('sends a Delete even when the baseline never held the entry', async () => {
    // After an import that left `personalities` out, the file keeps entries the baseline lacks;
    // a later create + delete of one of those names must still remove it from disk.
    const pending = draft({ display: { personality: '' } }, [{ path: ['personalities', 'poet'], version: 2 }])

    await saveDraftSnapshot(pending, 2, { display: { personality: '' } }, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({}, 'research', { unset: [['personalities', 'poet']] })
    expect(pending.removals).toEqual([])
  })

  it('replaces an entry deleted and re-created under the same name, keeping a later removal', async () => {
    // Merged over the old entry, the new personality kept the deleted one's tone in its prompt.
    const pending = draft({ personalities: { poet: { description: 'Verse', system_prompt: 'old', tone: 'Stern' } } }, [
      { path: ['personalities', 'poet'], version: 1 },
      { path: ['personalities', 'poet'], version: 3 }
    ])

    const recreated = { personalities: { poet: { description: 'Verse', system_prompt: 'new' } } }
    await saveDraftSnapshot(pending, 2, recreated, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith(recreated, 'research', { unset: [['personalities', 'poet']] })
    expect(pending.removals).toEqual([{ path: ['personalities', 'poet'], version: 3 }])
  })

  it('writes explicit defaults without copying untouched effective siblings', async () => {
    const baseline = { agent: { reasoning_effort: 'high' }, desktop: { repo_scan_roots: ['shared'] } }
    const pending = draft(baseline, [])
    const version = recordDraftEdit(pending, { paths: ['agent.reasoning_effort'] })

    await saveDraftSnapshot(pending, version, baseline, 'failed')

    expect(saveHermesConfig).toHaveBeenCalledWith({ agent: { reasoning_effort: 'high' } }, 'research', { unset: [] })
    expect(pending.editedPaths.size).toBe(0)
  })

  it('retains a newer write to the same path while an earlier save completes', async () => {
    const pending = draft({ checkpoints: { enabled: false } }, [])
    const first = recordDraftEdit(pending, { paths: ['checkpoints.enabled'] })
    const slow = Promise.withResolvers<{ ok: boolean }>()
    vi.mocked(saveHermesConfig).mockReturnValueOnce(slow.promise)
    const saving = saveDraftSnapshot(pending, first, { checkpoints: { enabled: true } }, 'failed')
    const second = recordDraftEdit(pending, { paths: ['checkpoints.enabled'] })
    slow.resolve({ ok: true })
    await saving

    expect(pending.editedPaths.get('checkpoints.enabled')).toEqual([second])
    await saveDraftSnapshot(pending, second, { checkpoints: { enabled: false } }, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith({ checkpoints: { enabled: false } }, 'research', { unset: [] })
  })

  it('does not resend an edited path absent from a later imported snapshot', async () => {
    const pending = draft({ desktop: { repo_scan_roots: ['shared'] } }, [])
    const first = recordDraftEdit(pending, { paths: ['desktop.repo_scan_roots'] })
    const imported = { checkpoints: { enabled: true } }
    const second = recordDraftEdit(pending, { paths: ['checkpoints.enabled'] })
    await saveDraftSnapshot(pending, first, { desktop: { repo_scan_roots: ['user'] } }, 'failed')
    await saveDraftSnapshot(pending, second, imported, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith(imported, 'research', { unset: [] })
  })

  it('keeps failed write and removal intent retryable', async () => {
    const baseline = { display: { personality: 'poet' }, personalities: { poet: 'Verse.' } }
    const pending = draft(baseline, [])
    const version = recordDraftEdit(pending, { paths: ['display.personality'], removed: [['personalities', 'poet']] })
    vi.mocked(saveHermesConfig).mockResolvedValueOnce({ ok: false })

    await expect(saveDraftSnapshot(pending, version, { display: { personality: '' } }, 'failed')).rejects.toThrow('failed')
    expect(pending.baseline).toBe(baseline)
    expect(pending.savedVersion).toBe(0)
    expect(pending.editedPaths.get('display.personality')).toEqual([version])
    expect(pending.removals).toEqual([{ path: ['personalities', 'poet'], version }])
    await saveDraftSnapshot(pending, version, { display: { personality: '' } }, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith({ display: { personality: '' } }, 'research', {
      unset: [['personalities', 'poet']]
    })
  })

  it.each(['constructor', '__proto__', 'literal.name'])('edits and removes a literal personality key %s safely', async name => {
    const baseline = { agent: { personalities: { [name]: { system_prompt: 'Old', tone: 'Stern' }, bard: 'Sing.' } } }
    const pending = draft(baseline, [])
    const path = ['agent', 'personalities', name]
    const version = recordDraftEdit(pending, { personalities: [path] })
    const snapshot = { agent: { personalities: { [name]: { system_prompt: 'New', tone: 'Stern' }, bard: 'Sing.' } } }

    await saveDraftSnapshot(pending, version, snapshot, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith({ agent: { personalities: { [name]: { system_prompt: 'New' } } } },
      'research', { unset: [] })
    const removed = recordDraftEdit(pending, { removed: [path] })
    await saveDraftSnapshot(pending, removed, { agent: { personalities: { bard: 'Sing.' } } }, 'failed')
    expect(saveHermesConfig).toHaveBeenLastCalledWith({}, 'research', { unset: [path] })
    expect(Object.prototype.hasOwnProperty.call(Object.prototype, 'system_prompt')).toBe(false)
  })

  it('does not allow arbitrary segment paths through personality editing', () => {
    const pending = draft({}, [])
    expect(() => recordDraftEdit(pending, { removed: [['providers', 'constructor']] })).toThrow('Expected a personality entry path')
    expect(() => recordDraftEdit(pending, { personalities: [['__proto__', 'polluted']] })).toThrow('Expected a personality entry path')
    expect(pending.removals).toEqual([])
    expect(pending.personalityEdits).toEqual([])
  })
})
