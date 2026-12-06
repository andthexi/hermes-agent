// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  getHermesConfigRecord,
  peekConfigReadOrigin,
  retainConfigReadOrigin,
  saveHermesConfig,
  saveHermesConfigRecord,
  setApiRequestConnection,
  setApiRequestProfile
} from '@/hermes'
import { withConfigDisplayLanguage } from '@/i18n'
import type { HermesConfigRecord } from '@/types/hermes'

describe('config read/write route binding', () => {
  let api: ReturnType<typeof vi.fn>

  beforeEach(() => {
    api = vi.fn(async (request: { method?: string }) =>
      request.method === 'PUT' ? { ok: true } : { model: 'from-read' }
    )
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api }
    })
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  })

  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    vi.restoreAllMocks()
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('keeps legacy normalized-raw query and profile routing beside an exact source view', async () => {
    setApiRequestConnection('connection-a')
    await getHermesConfigRecord('worker', { includeDefaults: false })
    await getHermesConfigRecord('worker', { rawSource: true })

    expect(api).toHaveBeenNthCalledWith(1, expect.objectContaining({
      connectionId: 'connection-a', profile: 'worker', path: '/api/config?include_defaults=false'
    }))
    expect(api).toHaveBeenNthCalledWith(2, expect.objectContaining({
      connectionId: 'connection-a', profile: 'worker', path: '/api/config?raw_source=true'
    }))
  })

  it('locale edits retain the captured route and only submit the explicit language path', async () => {
    setApiRequestConnection('connection-a')
    setApiRequestProfile('worker')
    const source = await getHermesConfigRecord(undefined, { includeDefaults: false })
    const localePatch = withConfigDisplayLanguage(source, 'fr')

    setApiRequestConnection('connection-b')
    await saveHermesConfig(localePatch, undefined, { preserveLanguage: true })

    expect(api.mock.calls.at(-1)?.[0]).toEqual(expect.objectContaining({
      connectionId: 'connection-a',
      path: '/api/config?preserve_language=true',
      profile: 'worker',
      method: 'PUT',
      body: {
        config: { display: { language: 'fr' } },
        write_mode: 'explicit_patch',
        unset_paths: []
      }
    }))
  })

  it('config record read from A cannot be written to B after primary changes', async () => {
    setApiRequestConnection('connection-a')
    setApiRequestProfile('default')

    const record = await getHermesConfigRecord()

    expect(peekConfigReadOrigin(record)).toEqual({ connectionId: 'connection-a', profile: 'default' })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'connection-a', path: '/api/config', profile: 'default' })
    )

    setApiRequestConnection('connection-b')
    await saveHermesConfig(record)

    const puts = api.mock.calls.filter(call => call[0].method === 'PUT')

    expect(puts).toHaveLength(1)
    expect(puts[0][0]).toEqual(
      expect.objectContaining({
        connectionId: 'connection-a',
        method: 'PUT',
        path: '/api/config',
        profile: 'default'
      })
    )
    expect(puts[0][0].body).toEqual({
      config: record,
      write_mode: 'explicit_patch',
      unset_paths: []
    })
    expect(puts.filter(call => call[0].connectionId === 'connection-b')).toHaveLength(0)
  })

  it('keeps general raw unsets distinct from literal personality-entry removals', async () => {
    const owner = { connectionId: 'connection-a', profile: 'worker' }
    await saveHermesConfig({}, owner, {
      unsetPaths: ['providers.custom.models.literal\\.name'],
      unset: [['personalities', 'literal.name'], ['agent', 'personalities', 'constructor']]
    })
    expect(api).toHaveBeenLastCalledWith(expect.objectContaining({
      ...owner,
      method: 'PUT',
      body: {
        config: {}, write_mode: 'explicit_patch', unset_paths: ['providers.custom.models.literal\\.name'],
        unset: [['personalities', 'literal.name'], ['agent', 'personalities', 'constructor']]
      }
    }))

    await saveHermesConfigRecord({}, owner, ['desktop.repo_scan_roots'])
    expect(api).toHaveBeenLastCalledWith(expect.objectContaining({
      ...owner,
      body: { config: {}, write_mode: 'explicit_patch', unset_paths: ['desktop.repo_scan_roots'] }
    }))
  })

  it('keeps delayed reads and derived writes isolated for the same profile on two gateways', async () => {
    const readA = Promise.withResolvers<HermesConfigRecord>()
    const readB = Promise.withResolvers<HermesConfigRecord>()
    api.mockReturnValueOnce(readA.promise)
    api.mockReturnValueOnce(readB.promise)

    const ownerA = Object.freeze({ connectionId: 'connection-a', profile: 'worker' })
    const ownerB = Object.freeze({ connectionId: 'connection-b', profile: 'worker' })
    const pendingA = getHermesConfigRecord(ownerA)
    const pendingB = getHermesConfigRecord(ownerB)
    setApiRequestConnection('unrelated-gateway')
    setApiRequestProfile('unrelated-profile')

    readB.resolve({ model: 'model-b' })
    const recordB = await pendingB
    await saveHermesConfig(retainConfigReadOrigin({ ...recordB, model: 'updated-b' }, recordB))
    readA.resolve({ model: 'model-a' })
    const recordA = await pendingA
    await saveHermesConfig(retainConfigReadOrigin({ ...recordA, model: 'updated-a' }, recordA))

    expect(api.mock.calls.map(([request]) => request)).toEqual([
      { ...ownerA, priority: 'foreground', path: '/api/config' },
      { ...ownerB, priority: 'foreground', path: '/api/config' },
      {
        ...ownerB,
        priority: 'foreground',
        path: '/api/config',
        method: 'PUT',
        body: { config: { model: 'updated-b' }, write_mode: 'explicit_patch', unset_paths: [] }
      },
      {
        ...ownerA,
        priority: 'foreground',
        path: '/api/config',
        method: 'PUT',
        body: { config: { model: 'updated-a' }, write_mode: 'explicit_patch', unset_paths: [] }
      }
    ])
  })
})
