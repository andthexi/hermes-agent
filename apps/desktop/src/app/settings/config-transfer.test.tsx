// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { createRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/hermes'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $settingsScopeOverride } from '@/store/settings-scope'

import { useConfigTransfer } from './config-transfer'

afterEach(() => {
  $settingsScopeOverride.set(null)
  settleConfirm(false)
  setApiRequestConnection(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.restoreAllMocks()
})

it('exports raw settings and replaces only the Applies-to profile on reset', async () => {
  const raw = { _config_version: 12, model: { default: '${MODEL}', provider: 'fixture' },
    personalities: { 'poet.name': 'Verse' }, custom: 'raw-only' }
  const api = vi.fn(async (request: { method?: string }) => request.method === 'PUT' ? { ok: true } : raw)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  $settingsScopeOverride.set('worker')
  URL.createObjectURL = vi.fn(() => 'blob:config')
  URL.revokeObjectURL = vi.fn()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  const { result } = renderHook(() => useConfigTransfer(createRef<HTMLInputElement>()))
  await act(() => result.current.exportConfig())
  expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/config?raw_source=true', profile: 'worker' }))
  let reset: Promise<void> | undefined
  act(() => { reset = result.current.resetConfig() })
  await vi.waitFor(() => expect($confirmRequest.get()).not.toBeNull())
  expect($confirmRequest.get()?.details).toEqual([{ label: 'Applies to', value: 'worker' }])
  await act(async () => { settleConfirm(true); await reset })
  const writes = api.mock.calls.filter(([request]) => request.method === 'PUT')
  expect(writes).toHaveLength(1)
  expect(writes[0][0]).toEqual(expect.objectContaining({
    path: '/api/config/raw', profile: 'worker', method: 'PUT', body: { yaml_text: '{"_config_version":12}' }
  }))
})
