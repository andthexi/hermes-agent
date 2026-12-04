import type { ReactNode } from 'react'

import type { ConfigFieldSchema } from '@/types/config-field-schema'

import { AgentConfigFields } from './agent-config-fields'
import { EmptyState } from './primitives'
import { SettingsCard } from './settings-card'

interface ConfigFieldsPresentationProps {
  showEmptyState: boolean
  visibleFields: [string, ConfigFieldSchema][]
  sectionId: string
  compactAgent: boolean
  advancedExtra?: ReactNode
  renderField: (entry: [string, ConfigFieldSchema]) => ReactNode
  emptyDesc: string
  emptyTitle: string
}

export function ConfigFieldsPresentation({
  showEmptyState,
  visibleFields,
  sectionId,
  compactAgent,
  advancedExtra,
  renderField,
  emptyDesc,
  emptyTitle
}: ConfigFieldsPresentationProps) {
  if (showEmptyState) {
    return <EmptyState description={emptyDesc} title={emptyTitle} />
  }

  if (visibleFields.length === 0) {
    return null
  }

  if (compactAgent) {
    return (
      <AgentConfigFields
        advancedExtra={advancedExtra}
        fields={visibleFields}
        renderField={renderField}
        sectionId={sectionId}
      />
    )
  }

  return <SettingsCard classicClassName="grid gap-1">{visibleFields.map(renderField)}</SettingsCard>
}
