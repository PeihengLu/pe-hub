import { useEffect, useState } from 'react'
import ModelDataPanel from '@apps/ensemble/components/ModelDataPanel'
import type { ExportResponse } from '@apps/database/services/peDbApi'
import {
  type DataNodeData,
  type PipelineDataState,
} from '@apps/ensemble/utils/pipelineGraphTypes'

interface DataBlockModalProps {
  open: boolean
  nodeId: string
  value: DataNodeData
  onClose: () => void
  onSave: (nodeId: string, next: DataNodeData) => void
}

export default function DataBlockModal({
  open,
  nodeId,
  value,
  onClose,
  onSave,
}: DataBlockModalProps) {
  const [draft, setDraft] = useState<DataNodeData>(value)
  const [previewData, setPreviewData] = useState<ExportResponse | undefined>()

  useEffect(() => {
    if (!open) return
    setDraft(value)
    setPreviewData(undefined)
    // Reset only when opening a (possibly different) node.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, nodeId])

  if (!open) return null

  const setData = (patch: Partial<PipelineDataState>) => {
    setDraft((prev) => ({ ...prev, data: { ...prev.data, ...patch } }))
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <button
        type="button"
        aria-label="Close"
        className="absolute inset-0 bg-header/50"
        onClick={onClose}
      />
      <div className="relative w-full max-w-4xl max-h-[90vh] overflow-y-auto rounded-xl border border-line bg-surface shadow-xl">
        <div className="sticky top-0 z-10 flex items-center justify-between gap-3 border-b border-line bg-surface px-6 py-4">
          <div>
            <h2 className="text-lg font-semibold text-ink">Dataset definition</h2>
            <p className="text-sm text-ink-muted">
              Train and Fine-tune use the training side of this split. Evaluate uses the test side.
            </p>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              className="rounded-lg border border-line px-3 py-1.5 text-sm text-ink-muted hover:bg-canvas"
              onClick={onClose}
            >
              Cancel
            </button>
            <button
              type="button"
              className="rounded-lg bg-primary-600 px-3 py-1.5 text-sm font-medium text-header hover:bg-primary-700"
              onClick={() => {
                onSave(nodeId, draft)
                onClose()
              }}
            >
              Save
            </button>
          </div>
        </div>

        <div className="p-6 space-y-4">
          <div>
            <label className="block text-sm font-medium text-ink-muted mb-2">Label</label>
            <input
              value={draft.label}
              onChange={(event) =>
                setDraft((prev) => ({ ...prev, label: event.target.value }))
              }
              className="w-full px-3 py-2 border border-line-strong rounded-lg"
            />
          </div>

          <ModelDataPanel
            mode="pipeline"
            modelName="deepprime"
            filterRows={draft.data.filterRows}
            onFilterRowsChange={(filterRows) => setData({ filterRows })}
            splitStrategy={draft.data.splitStrategy}
            onSplitStrategyChange={(splitStrategy) => setData({ splitStrategy })}
            trainPct={draft.data.trainPct}
            onTrainPctChange={(trainPct) => setData({ trainPct })}
            valPct={draft.data.valPct}
            onValPctChange={(valPct) => setData({ valPct })}
            testPct={draft.data.testPct}
            onTestPctChange={(testPct) => setData({ testPct })}
            cvFolds={draft.data.cvFolds}
            onCvFoldsChange={(cvFolds) => setData({ cvFolds })}
            useOriginalFold={draft.data.useOriginalFold}
            onUseOriginalFoldChange={(useOriginalFold) => setData({ useOriginalFold })}
            originalFoldTestValue={draft.data.originalFoldTestValue}
            onOriginalFoldTestValueChange={(originalFoldTestValue) =>
              setData({ originalFoldTestValue })
            }
            splitRandomState={draft.data.splitRandomState}
            onSplitRandomStateChange={(splitRandomState) => setData({ splitRandomState })}
            batchMode={false}
            onBatchModeChange={() => undefined}
            previewData={previewData}
            onPreviewDataChange={setPreviewData}
          />
        </div>
      </div>
    </div>
  )
}
