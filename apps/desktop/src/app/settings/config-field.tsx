import { type ReactNode, useEffect, useRef, useState } from 'react'

import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { prettyName } from '@/lib/text'
import type { ConfigFieldSchema } from '@/types/config-field-schema'

import { renderConfigFieldSelect } from './config-field-select'
import { renderConfigFieldValue } from './config-field-value'
import { CONTROL_TEXT, FIELD_DESCRIPTIONS, FIELD_LABELS } from './constants'
import { FallbackModelsField } from './fallback-models-field'
import { fieldCopyForSchemaKey } from './field-copy'
import { fieldDisplayValue, schemaSelectOptions } from './helpers'
import { ListRow, ToggleRow } from './primitives'

export interface ConfigFieldProps {
  schemaKey: string
  schema: ConfigFieldSchema
  value: unknown
  enumOptions?: string[]
  /** A switch the machine running Hermes cannot honour; the caller explains why in the description. */
  disabled?: boolean
  /** Options listed but not selectable on that machine (shown dimmed). */
  disabledOptions?: readonly string[]
  optionLabels?: Record<string, string>
  /** Per-option note shown beside the label in the open list only (e.g. a provider's readiness). */
  optionHints?: Record<string, string>
  onChange: (value: unknown) => void
  descriptionExtra?: ReactNode
  descriptionOverride?: string
  /** Page-specific title (agent settings name rows as the Figma page draws them). */
  labelOverride?: string
  placeholder?: string
}

export function parseListFieldDraft(raw: string): string[] {
  return raw
    .split(',')
    .map(item => item.trim())
    .filter(Boolean)
}

/**
 * One generic config row: label + description resolved from the i18n field
 * copy (falling back to the schema description), and a control picked from the
 * field schema — Switch for booleans, Select for enums, free-input combobox
 * (Input + datalist) for FREE_INPUT_KEYS voice/model names, and Input/Textarea
 * for the rest. Shared by the Settings config sections and the Capabilities
 * TTS provider panel so both surfaces render identical fields.
 */
export function ConfigField({
  schemaKey,
  schema,
  value: storedValue,
  enumOptions,
  disabled,
  disabledOptions,
  optionLabels,
  optionHints,
  onChange,
  descriptionExtra,
  descriptionOverride,
  labelOverride,
  placeholder
}: ConfigFieldProps) {
  const { t } = useI18n()
  const value = fieldDisplayValue(schemaKey, storedValue)
  const c = t.settings.config

  const label =
    labelOverride ??
    fieldCopyForSchemaKey(t.settings.fieldLabels, schemaKey) ??
    fieldCopyForSchemaKey(FIELD_LABELS, schemaKey) ??
    prettyName(schemaKey.split('.').pop() ?? schemaKey)

  const normalize = (v: string) =>
    v
      .toLowerCase()
      .normalize('NFC')
      .replace(/[^\p{L}\p{M}\p{N}]+/gu, '')

  const rawDescription = (
    descriptionOverride ??
    fieldCopyForSchemaKey(t.settings.fieldDescriptions, schemaKey) ??
    fieldCopyForSchemaKey(FIELD_DESCRIPTIONS, schemaKey) ??
    schema.description ??
    ''
  ).trim()

  const normalizedDesc = normalize(rawDescription)

  const description =
    rawDescription && normalizedDesc !== normalize(label) && normalizedDesc !== normalize(schemaKey)
      ? rawDescription
      : undefined

  const mergeDescription = schema.plugin_default ? schema.merge_description : undefined
  const fullDescription = [description, mergeDescription].filter(Boolean).join(' ')
  const descriptionNode: ReactNode = descriptionExtra ? (
    <span className="inline-flex flex-wrap items-center gap-x-3 gap-y-1">
      {fullDescription}
      {descriptionExtra}
    </span>
  ) : (
    fullDescription || undefined
  )

  // Every config row is addressable by its canonical schema key, so a tour can
  // point at one setting (`[data-tour="field-model"]`) without hunting through
  // the section for an nth-child path. See lib/tour.
  const dataTour = `field-${schemaKey}`

  const row = (action: ReactNode) => (
    <ListRow action={action} data-tour={dataTour} description={descriptionNode} title={label} />
  )

  // Editors too big for the control column (textareas, structured lists) take
  // the full width under the description.
  const wideRow = (editor: ReactNode) => (
    <ListRow
      below={<div className="mt-3">{editor}</div>}
      data-tour={dataTour}
      description={descriptionNode}
      title={label}
      wide
    />
  )

  // `fallback_providers` is a list of {provider, model} objects; the generic
  // `list` branch below would stringify them to "[object Object]". Render the
  // dedicated structured editor instead.
  if (schemaKey === 'fallback_providers') {
    return wideRow(<FallbackModelsField onChange={onChange} value={value} />)
  }

  if (schema.type === 'boolean') {
    return (
      <ToggleRow
        checked={Boolean(value)}
        data-tour={dataTour}
        description={descriptionNode}
        disabled={disabled}
        label={label}
        onChange={onChange}
      />
    )
  }

  const selectOptions = enumOptions ?? schemaSelectOptions(schemaKey, schema, value)

  const selectField = renderConfigFieldSelect({
    copy: c,
    disabledOptions,
    onChange,
    optionHints,
    optionLabels,
    options: selectOptions,
    renderRow: row,
    schema,
    schemaKey,
    value
  })

  if (selectField !== undefined) {
    return selectField
  }

  return renderConfigFieldValue({
    listField: (
      <ListField
        disabled={disabled}
        onChange={onChange}
        placeholder={placeholder ?? c.commaSeparated}
        value={value}
      />
    ),
    notSetLabel: c.notSet,
    onChange,
    renderRow: row,
    renderWideRow: wideRow,
    schema,
    value
  })
}

function ListField({
  value,
  onChange,
  placeholder,
  disabled
}: {
  value: unknown
  onChange: (value: unknown) => void
  placeholder: string
  disabled?: boolean
}) {
  const normalizedValue = Array.isArray(value) ? value.join(', ') : String(value ?? '')
  const [draft, setDraft] = useState(normalizedValue)
  const focusedRef = useRef(false)

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(normalizedValue)
    }
  }, [normalizedValue])

  const commitDraft = () => {
    if (disabled) {
      return
    }
    const parsed = parseListFieldDraft(draft)
    setDraft(parsed.join(', '))
    onChange(parsed)
  }

  return (
    <Input
      className={CONTROL_TEXT}
      disabled={disabled}
      onBlur={() => {
        focusedRef.current = false
        commitDraft()
      }}
      onChange={e => setDraft(e.target.value)}
      onFocus={() => {
        focusedRef.current = true
      }}
      onKeyDown={e => {
        if (e.key === 'Enter') {
          e.currentTarget.blur()
        }
      }}
      placeholder={placeholder}
      value={draft}
    />
  )
}
