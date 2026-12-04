import type { ReactNode } from 'react'

import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'
import type { ConfigFieldSchema } from '@/types/config-field-schema'

import { CONTROL_TEXT } from './constants'

type ConfigFieldRow = (editor: ReactNode) => ReactNode

interface ConfigFieldValueProps {
  notSetLabel: string
  onChange: (value: unknown) => void
  renderRow: ConfigFieldRow
  renderWideRow: ConfigFieldRow
  schema: ConfigFieldSchema
  value: unknown
  listField: ReactNode
}

export function renderConfigFieldValue({
  notSetLabel,
  onChange,
  renderRow,
  renderWideRow,
  schema,
  value,
  listField,
}: ConfigFieldValueProps): ReactNode {
  if (schema.type === 'number') {
    return renderRow(
      <Input
        className={CONTROL_TEXT}
        onChange={event => {
          const raw = event.target.value
          const number = raw === '' ? 0 : Number(raw)

          if (!Number.isNaN(number)) {
            onChange(number)
          }
        }}
        placeholder={notSetLabel}
        type="number"
        value={value === undefined || value === null ? '' : String(value)}
      />
    )
  }

  if (schema.type === 'list') {
    return renderRow(listField)
  }

  if (typeof value === 'object' && value !== null) {
    return renderWideRow(
      <Textarea
        className={cn('min-h-28 resize-y bg-background font-mono', CONTROL_TEXT)}
        onChange={event => {
          try {
            onChange(JSON.parse(event.target.value))
          } catch {
            /* keep last valid */
          }
        }}
        placeholder={notSetLabel}
        spellCheck={false}
        value={JSON.stringify(value, null, 2)}
      />
    )
  }

  if (schema.type === 'text' || String(value ?? '').length > 100) {
    return renderWideRow(
      <Textarea
        className={cn('min-h-24 resize-y bg-background', CONTROL_TEXT)}
        onChange={event => onChange(event.target.value)}
        placeholder={notSetLabel}
        value={String(value ?? '')}
      />
    )
  }

  return renderRow(
    <Input
      className={CONTROL_TEXT}
      onChange={event => onChange(event.target.value)}
      placeholder={notSetLabel}
      value={String(value ?? '')}
    />
  )
}
