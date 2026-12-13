import type { Dispatch, SetStateAction } from 'react'

import type { ProfileScope, SelectToolsetProviderResponse } from '@/hermes'
import type { ConfigFieldSchema } from '@/types/config-field-schema'
import type { HermesConfigRecord } from '@/types/hermes'

import type { ConfigDraftEdit } from './config-draft'
import { DelegationRouteRow } from './delegation-route-row'
import { SubagentModelGate } from './delegation/subagent-model-gate'
import { configFieldValue, enumOptionsFor, getNested, isExternalMemoryProvider, setConfigField, setNested } from './helpers'
import { HostGatedConfigField } from './host-gated-config-field'
import { LiveVoiceAccess } from './live-voice-access'
import { MemoryConnect } from './memory/connect'
import { ProviderConfigPanel } from './memory/provider-config-panel'
import { PersonalityField } from './personality-field'
import { SttProviderField } from './stt-provider-field'

// Brand names stay identical on every voice-mode surface.
const VOICE_MODE_LABELS = {
  auto: 'Auto',
  chained: 'Chained',
  'gpt-live': 'GPT-Live',
  'grok-live': 'Grok Voice',
  'gemini-live': 'Gemini Live',
  'elevenlabs-live': 'ElevenLabs Realtime'
}

type AgentConfigRows = Record<string, readonly [string, string]>
type ConfigFieldEntry = [string, ConfigFieldSchema]
type RawConfigStatus = 'error' | 'loading' | 'ready'

interface ConfigSettingsFieldProps {
  entry: ConfigFieldEntry
  config: HermesConfigRecord
  compactAgent: boolean
  voiceModeDescription: string
  agentRows: AgentConfigRows
  scopeProfile: string | undefined
  requestScope: ProfileScope | undefined
  writeScope: ProfileScope | undefined
  rawConfigStatus: RawConfigStatus
  rawConfig: HermesConfigRecord | null
  elevenLabsVoiceOptions: string[] | null
  elevenLabsVoiceLabels: Record<string, string>
  loadingLabel: string
  failedLoadLabel: string
  setRawConfig: Dispatch<SetStateAction<HermesConfigRecord | null>>
  updateConfig: (next: HermesConfigRecord, edit?: ConfigDraftEdit) => void
  onCommandProvider: (value: string) => void
  onOwnedKeys: (keys: readonly string[]) => void
  onSelectProvider: (value: string, write: () => Promise<SelectToolsetProviderResponse>) => Promise<unknown>
}

function descriptionOverride(
  key: string, compactAgent: boolean, voiceModeDescription: string, agentRows: AgentConfigRows,
): string | undefined {
  if (!compactAgent) {
    return undefined
  }

  if (key === 'voice.voice_chat_mode') {
    return voiceModeDescription
  }

  return agentRows[key]?.[1]
}

function optionsFor(
  key: string, config: HermesConfigRecord, voiceOptions: string[] | null, schema: ConfigFieldSchema,
): string[] | undefined {
  const value = getNested(config, key)

  if (key === 'tts.elevenlabs.voice_id') {
    return enumOptionsFor(key, value, config, voiceOptions ?? undefined)
  }

  return enumOptionsFor(key, value, config, undefined, schema.options)
}

function labelsFor(
  key: string, voiceLabels: Record<string, string>,
): Record<string, string> | undefined {
  if (key === 'tts.elevenlabs.voice_id') {
    return voiceLabels
  }

  if (key === 'voice.voice_chat_mode') {
    return VOICE_MODE_LABELS
  }

  return undefined
}

function placeholderFor(
  isPluginList: boolean, status: RawConfigStatus, loadingLabel: string, failedLoadLabel: string,
): string | undefined {
  if (!isPluginList || status === 'ready') {
    return undefined
  }

  return status === 'loading' ? loadingLabel : failedLoadLabel
}

function valueFor(
  key: string, config: HermesConfigRecord, rawConfig: HermesConfigRecord | null, isPluginList: boolean,
): unknown {
  if (isPluginList) {
    return rawConfig ? getNested(rawConfig, key) : undefined
  }

  return configFieldValue(config, key)
}

export function ConfigSettingsField({
  entry,
  config,
  compactAgent,
  voiceModeDescription,
  agentRows,
  scopeProfile,
  requestScope,
  writeScope,
  rawConfigStatus,
  rawConfig,
  elevenLabsVoiceOptions,
  elevenLabsVoiceLabels,
  loadingLabel,
  failedLoadLabel,
  setRawConfig,
  updateConfig,
  onCommandProvider,
  onOwnedKeys,
  onSelectProvider
}: ConfigSettingsFieldProps) {
  const [key, field] = entry
  const selectedScope = writeScope ?? scopeProfile
  const isPluginList = Boolean(field.plugin_default && field.type === 'list')
  const isDisabled = isPluginList && rawConfigStatus !== 'ready'
  const externalMemory = key === 'memory.provider' && isExternalMemoryProvider(getNested(config, key))

  if (key === 'delegation.model') {
    return (
      <div className="scroll-mt-6 rounded-lg" id={`setting-field-${key}`}>
        <SubagentModelGate scope={selectedScope}>
          <DelegationRouteRow config={config} onConfigChange={(next, paths) => updateConfig(next, { paths })} scope={selectedScope} />
        </SubagentModelGate>
      </div>
    )
  }

  if (key === 'stt.provider') {
    return (
      <div className="scroll-mt-6 rounded-lg" id={`setting-field-${key}`}>
        <SttProviderField
          config={config}
          descriptionOverride={descriptionOverride(key, compactAgent, voiceModeDescription, agentRows)}
          labelOverride={compactAgent ? agentRows[key]?.[0] : undefined}
          onCommandProvider={onCommandProvider}
          onOwnedKeys={onOwnedKeys}
          onSelect={onSelectProvider}
          profile={writeScope ?? requestScope}
          schema={field}
        />
      </div>
    )
  }

  if (key === 'display.personality') {
    return (
      <div className="scroll-mt-6 rounded-lg" id={`setting-field-${key}`}>
        <PersonalityField
          config={config}
          descriptionOverride={descriptionOverride(key, compactAgent, voiceModeDescription, agentRows)}
          enumOptions={optionsFor(key, config, elevenLabsVoiceOptions, field)}
          labelOverride={compactAgent ? agentRows[key]?.[0] : undefined}
          onConfigChange={updateConfig}
          profile={writeScope ?? requestScope}
          schema={field}
          schemaKey={key}
          value={configFieldValue(config, key)}
        />
      </div>
    )
  }

  const onFieldChange = (value: unknown) => {
    if (isDisabled) {
      return
    }

    if (isPluginList) {
      setRawConfig(previous => previous ? setNested(previous, key, value) : previous)
    }

    updateConfig(setConfigField(config, key, value), {
      paths: [key, ...(key === 'display.show_reasoning' ? ['display.platforms.cli.show_reasoning'] : [])]
    })
  }

  return (
    <div className="scroll-mt-6 rounded-lg" id={`setting-field-${key}`}>
      <HostGatedConfigField
        descriptionExtra={externalMemory
          ? <MemoryConnect profile={scopeProfile} provider={String(getNested(config, key))} />
          : undefined}
        descriptionOverride={descriptionOverride(key, compactAgent, voiceModeDescription, agentRows)}
        disabled={isDisabled}
        enumOptions={optionsFor(key, config, elevenLabsVoiceOptions, field)}
        labelOverride={compactAgent ? agentRows[key]?.[0] : undefined}
        onChange={onFieldChange}
        optionLabels={labelsFor(key, elevenLabsVoiceLabels)}
        placeholder={placeholderFor(isPluginList, rawConfigStatus, loadingLabel, failedLoadLabel)}
        profile={writeScope ?? requestScope}
        schema={field}
        schemaKey={key}
        value={valueFor(key, config, rawConfig, isPluginList)}
      />
      {key === 'voice.voice_chat_mode' ? (
        <LiveVoiceAccess
          authFor={authKey => getNested(config, authKey)}
          onAuthChange={(authKey, value) => updateConfig(setConfigField(config, authKey, value), { paths: [authKey] })}
          profile={scopeProfile}
        />
      ) : null}
      {externalMemory
        ? <ProviderConfigPanel key={String(getNested(config, key))} profile={scopeProfile} provider={String(getNested(config, key))} />
        : null}
    </div>
  )
}
