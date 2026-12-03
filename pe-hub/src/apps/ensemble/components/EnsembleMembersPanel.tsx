import { Plus, Trash2 } from 'lucide-react'
import Card from '@components/Card'
import SelectMenu from '@components/SelectMenu'
import type { EnsembleKind, Model, WeightSet } from '@apps/ensemble/services/api'
import type { CombineMethod } from '@apps/ensemble/config/combineMethods'
import { combineMethodOption } from '@apps/ensemble/config/combineMethods'
import { weightMenuEntries } from '@apps/ensemble/utils/weightSelectOptions'

export interface EnsembleMemberRow {
  id: string
  modelName: string
  weightId: string
  memberWeight: string
}

interface EnsembleMembersPanelProps {
  models: Model[] | undefined
  weightSetsByModel: Record<string, WeightSet[] | undefined>
  loadingModelNames: readonly string[]
  failedModelNames: readonly string[]
  members: EnsembleMemberRow[]
  onMembersChange: (members: EnsembleMemberRow[]) => void
  kind: EnsembleKind
  onKindChange: (kind: EnsembleKind) => void
  combine: CombineMethod
  onCombineChange: (value: CombineMethod) => void
  combineOptions: Record<string, unknown>
  onCombineOptionsChange: (options: Record<string, unknown>) => void
  combineOptionsList: Array<{ id: CombineMethod; label: string; description: string }>
}

function newMemberId(): string {
  return `member-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export function createDefaultMember(modelName = 'deepprime'): EnsembleMemberRow {
  return {
    id: newMemberId(),
    modelName,
    weightId: '',
    memberWeight: '1',
  }
}

export function deepEnsembleIssue(members: EnsembleMemberRow[]): string | null {
  const modelNames = new Set(members.map((member) => member.modelName))
  if (modelNames.size !== 1) {
    return 'A deep ensemble uses one model and several of its weight sets.'
  }
  const weightIds = members.map((member) => member.weightId).filter((weightId) => weightId)
  if (weightIds.length === members.length && new Set(weightIds).size !== weightIds.length) {
    return 'Each deep-ensemble member needs a different weight set.'
  }
  return null
}

const KIND_CHOICES: Array<{ id: EnsembleKind; label: string; description: string }> = [
  {
    id: 'join',
    label: 'Join predictions',
    description: 'Fuse members with a combine method. Models can differ.',
  },
  {
    id: 'deep',
    label: 'Deep ensemble',
    description:
      'Several independently trained weight sets of one model. The score is their mean, and the standard deviation across members is the uncertainty.',
  },
]

export default function EnsembleMembersPanel({
  models,
  weightSetsByModel,
  loadingModelNames,
  failedModelNames,
  members,
  onMembersChange,
  kind,
  onKindChange,
  combine,
  onCombineChange,
  combineOptions,
  onCombineOptionsChange,
  combineOptionsList,
}: EnsembleMembersPanelProps) {
  const selectedCombine = combineMethodOption(combine)
  const sharedModel = members[0]?.modelName ?? models?.[0]?.name ?? 'deepprime'

  const updateMember = (id: string, patch: Partial<EnsembleMemberRow>) => {
    onMembersChange(
      members.map((member) => (member.id === id ? { ...member, ...patch } : member))
    )
  }

  const removeMember = (id: string) => {
    if (members.length <= 2) return
    onMembersChange(members.filter((member) => member.id !== id))
  }

  const addMember = () => {
    const fallbackModel =
      kind === 'deep'
        ? sharedModel
        : (members[members.length - 1]?.modelName ?? models?.[0]?.name ?? 'deepprime')
    onMembersChange([...members, createDefaultMember(fallbackModel)])
  }

  const selectKind = (next: EnsembleKind) => {
    if (next === 'deep') {
      onMembersChange(
        members.map((member) =>
          member.modelName === sharedModel ? member : { ...member, modelName: sharedModel, weightId: '' }
        )
      )
      onCombineChange('mean')
    }
    onKindChange(next)
  }

  const selectSharedModel = (modelName: string) => {
    onMembersChange(
      members.map((member) => ({ ...member, modelName, weightId: '' }))
    )
  }

  return (
    <Card title={kind === 'deep' ? 'Deep ensemble' : 'Ensemble members & fusion'}>
      <div className="space-y-4">
        <div>
          <p className="mb-2 text-sm font-medium text-ink-muted">Ensemble type</p>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {KIND_CHOICES.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => selectKind(item.id)}
                className={`rounded-lg border px-3 py-2 text-left ${
                  kind === item.id
                    ? 'border-primary-500 bg-primary-50 ring-1 ring-primary-500'
                    : 'border-line hover:border-line-strong'
                }`}
              >
                <span className="block text-sm font-medium text-ink">{item.label}</span>
                <span className="mt-1 block text-xs text-ink-faint">{item.description}</span>
              </button>
            ))}
          </div>
        </div>

        {kind === 'join' ? (
          <div>
            <label className="block text-sm font-medium text-ink-muted mb-2">Combine method</label>
            <SelectMenu
              value={combine}
              onChange={(value) => onCombineChange(value as CombineMethod)}
              aria-label="Combine method"
              options={combineOptionsList.map((option) => ({
                value: option.id,
                label: option.label,
              }))}
            />
            {selectedCombine && (
              <p className="mt-2 text-sm text-ink-muted">{selectedCombine.description}</p>
            )}
          </div>
        ) : (
          <p className="text-sm text-ink-muted">
            Point prediction is the mean of the members. Uncertainty is their standard deviation:
            each ranked design shows it, and an evaluation job summarizes it over the test set.
            Train the weight sets separately, for example with different seeds, then add one member
            per run.
          </p>
        )}

        {kind === 'join' && selectedCombine?.needsTrimCount && (
          <div>
            <label className="block text-sm font-medium text-ink-muted mb-2">
              Trim count (per end)
            </label>
            <input
              type="number"
              min={0}
              step={1}
              value={String(combineOptions.trim_count ?? 1)}
              onChange={(event) =>
                onCombineOptionsChange({
                  ...combineOptions,
                  trim_count: Number(event.target.value),
                })
              }
              className="w-full px-3 py-2 border border-line-strong rounded-lg focus:outline-none focus:ring-2 focus:ring-primary-500"
            />
          </div>
        )}

        {kind === 'deep' && (
          <div>
            <label className="block text-sm font-medium text-ink-muted mb-2">Model</label>
            <SelectMenu
              value={sharedModel}
              onChange={selectSharedModel}
              aria-label="Deep ensemble model"
              options={
                models?.map((model) => ({
                  value: model.name,
                  label: `${model.name} — ${model.description}`,
                })) ?? []
              }
            />
          </div>
        )}

        <div className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-ink">Members</h3>
            <button
              type="button"
              onClick={addMember}
              className="inline-flex items-center gap-1 rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-ink-muted hover:bg-canvas"
            >
              <Plus className="w-4 h-4" />
              Add member
            </button>
          </div>

          {members.map((member, index) => {
            const weightSets = weightSetsByModel[member.modelName]
            const takenWeightIds = new Set(
              members
                .filter((other) => other.id !== member.id)
                .map((other) => other.weightId)
                .filter(Boolean)
            )
            const availableWeights =
              kind === 'deep'
                ? weightSets?.filter(
                    (weight) => weight.id === member.weightId || !takenWeightIds.has(weight.id)
                  )
                : weightSets
            const hasWeights = (availableWeights?.length ?? 0) > 0
            const isLoadingWeights = loadingModelNames.includes(member.modelName)
            const weightsFailed = failedModelNames.includes(member.modelName)

            return (
              <div
                key={member.id}
                className="rounded-lg border border-line bg-canvas p-4 space-y-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="text-sm font-medium text-ink">Member {index + 1}</p>
                  <button
                    type="button"
                    onClick={() => removeMember(member.id)}
                    disabled={members.length <= 2}
                    className="text-ink-faint hover:text-red-600 disabled:opacity-40"
                    aria-label={`Remove member ${index + 1}`}
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>

                {kind === 'join' && (
                  <div>
                    <label className="block text-sm font-medium text-ink-muted mb-2">Model</label>
                    <SelectMenu
                      value={member.modelName}
                      onChange={(value) => {
                        updateMember(member.id, { modelName: value, weightId: '' })
                      }}
                      aria-label={`Member ${index + 1} model`}
                      options={
                        models?.map((model) => ({
                          value: model.name,
                          label: `${model.name} — ${model.description}`,
                        })) ?? []
                      }
                    />
                  </div>
                )}

                <div>
                  <label className="block text-sm font-medium text-ink-muted mb-2">
                    Weight set <span className="text-red-600">*</span>
                  </label>
                  <SelectMenu
                    value={member.weightId}
                    onChange={(value) => updateMember(member.id, { weightId: value })}
                    disabled={isLoadingWeights || weightsFailed || !hasWeights}
                    aria-label={`Member ${index + 1} weight set`}
                    placeholder={
                      isLoadingWeights
                        ? 'Loading weight sets…'
                        : weightsFailed
                          ? 'Could not load weight sets'
                          : hasWeights
                            ? 'Select a weight set…'
                            : kind === 'deep'
                              ? 'No further weight sets for this model'
                              : 'No weights registered'
                    }
                    options={weightMenuEntries(availableWeights, (weight) => ({
                      value: weight.id,
                      label: `${weight.label}${weight.source === 'vendor' ? ' [vendor]' : ''}`,
                    }))}
                  />
                </div>

                {kind === 'join' && selectedCombine?.needsMemberWeights && (
                  <div>
                    <label className="block text-sm font-medium text-ink-muted mb-2">
                      Member weight
                    </label>
                    <input
                      type="number"
                      min={0}
                      step="any"
                      value={member.memberWeight}
                      onChange={(event) =>
                        updateMember(member.id, { memberWeight: event.target.value })
                      }
                      className="w-full px-3 py-2 border border-line-strong rounded-lg focus:outline-none focus:ring-2 focus:ring-primary-500"
                    />
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>
    </Card>
  )
}
