// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { createRef, type ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $settingsScopeOverride } from '@/store/settings-scope'
import type { HermesConfigRecord } from '@/types/hermes'

const getHermesConfigRecord = vi.fn(async (..._args: unknown[]): Promise<HermesConfigRecord> => ({ model: { default: 'gpt-5' } }))
const getHermesConfigDefaults = vi.fn(async (..._args: unknown[]) => ({ model: { default: '' } }))
const saveHermesConfig = vi.fn(async (..._args: unknown[]) => ({ ok: true }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigDefaults: (...args: unknown[]) => getHermesConfigDefaults(...args),
  getHermesConfigRecord: (...args: unknown[]) => getHermesConfigRecord(...args),
  saveHermesConfig: (...args: unknown[]) => saveHermesConfig(...args)
}))

import { useConfigTransfer } from './config-transfer'
import { SettingsOwnerContext } from './profile-scope'

afterEach(() => {
  $settingsScopeOverride.set(null)
  settleConfirm(false)
  vi.clearAllMocks()
})

// HADESK-57: export and reset are rows on the same page as the "Applies to" selector, so they act on
// the profile it names, like every field above them, and the reset confirm says which one.
it('exports and resets the Applies-to profile, not the active one', async () => {
  $settingsScopeOverride.set('worker')
  URL.createObjectURL = vi.fn(() => 'blob:config')
  URL.revokeObjectURL = vi.fn()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
  const { result } = renderHook(() => useConfigTransfer(createRef<HTMLInputElement>()))

  await act(() => result.current.exportConfig())
  expect(getHermesConfigRecord).toHaveBeenCalledExactlyOnceWith('worker', { rawSource: true })

  let reset: Promise<void> | undefined
  act(() => {
    reset = result.current.resetConfig()
  })
  await vi.waitFor(() => expect($confirmRequest.get()).not.toBeNull())
  expect($confirmRequest.get()?.details).toEqual([{ label: 'Applies to', value: 'worker' }])
  expect(saveHermesConfig).not.toHaveBeenCalled()
  await act(async () => {
    settleConfirm(true)
    await reset
  })
  expect(getHermesConfigRecord).toHaveBeenNthCalledWith(2, 'worker', { rawSource: true })
  expect(getHermesConfigDefaults).not.toHaveBeenCalled()
  expect(saveHermesConfig).toHaveBeenCalledExactlyOnceWith({}, 'worker', { unsetPaths: ['model'] })
})

it('exports and resets the embedded owner, preserving the raw version marker', async () => {
  const owner = { connectionId: 'other-gateway', profile: 'worker' }
  $settingsScopeOverride.set('unrelated')
  getHermesConfigRecord.mockResolvedValueOnce({ model: { default: 'owner-model' } })
  getHermesConfigRecord.mockResolvedValueOnce({
    _config_version: 123,
    model: { default: 'owner-model' },
    personalities: { constructor: 'Build.' },
    desktop: { repo_scan_roots: ['own-root'] }
  })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <SettingsOwnerContext.Provider value={owner}>{children}</SettingsOwnerContext.Provider>
  )
  URL.createObjectURL = vi.fn(() => 'blob:config')
  URL.revokeObjectURL = vi.fn()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
  const { result } = renderHook(() => useConfigTransfer(createRef<HTMLInputElement>()), { wrapper })

  await act(() => result.current.exportConfig())
  expect(getHermesConfigRecord).toHaveBeenCalledExactlyOnceWith(owner, { rawSource: true })
  let reset: Promise<void> | undefined
  act(() => { reset = result.current.resetConfig() })
  await vi.waitFor(() => expect($confirmRequest.get()).not.toBeNull())
  expect($confirmRequest.get()?.details).toEqual([{ label: 'Applies to', value: 'worker' }])
  expect(saveHermesConfig).not.toHaveBeenCalled()
  await act(async () => {
    settleConfirm(true)
    await reset
  })
  expect(getHermesConfigRecord).toHaveBeenNthCalledWith(2, owner, { rawSource: true })
  expect(saveHermesConfig).toHaveBeenCalledExactlyOnceWith({}, owner, {
    unsetPaths: ['model', 'personalities', 'desktop']
  })
  expect(getHermesConfigDefaults).not.toHaveBeenCalled()
})
