import { describe, expect, it } from 'vitest'
import { exportPipelineShell, validatePipeline } from '@apps/ensemble/utils/pipelineExport'
import {
  createPipelineStep,
  shellVarForStep,
  type PipelineStep,
} from '@apps/ensemble/utils/pipelineTypes'

function withFilters(step: PipelineStep): PipelineStep {
  return {
    ...step,
    data: {
      ...step.data,
      filterRows: [
        { attribute: 'study', values: ['deepprime'] },
        { attribute: 'dataset', values: ['library2'] },
      ],
    },
  }
}

describe('pipelineExport', () => {
  it('chains mixed-architecture ensemble members from prior train steps', () => {
    const baseA = withFilters(createPipelineStep('train', 0))
    baseA.label = 'train deepprime'
    baseA.modelName = 'deepprime'

    const baseB = withFilters(createPipelineStep('train', 1))
    baseB.label = 'train pridict2'
    baseB.modelName = 'pridict2'

    const ensemble = withFilters(createPipelineStep('ensemble', 2))
    ensemble.label = 'join mixed'
    ensemble.ensembleKind = 'join'
    ensemble.combine = 'mean'
    ensemble.members = [
      { source: 'step', stepId: baseA.id, memberWeight: '1' },
      { source: 'step', stepId: baseB.id, memberWeight: '1' },
    ]

    const steps = [baseA, baseB, ensemble]
    expect(validatePipeline(steps)).toBeNull()

    const script = exportPipelineShell(steps)
    expect(script).toContain('peen train')
    expect(script).toContain(`--model 'deepprime'`)
    expect(script).toContain(`--model 'pridict2'`)
    expect(script).toContain('peen ensemble')
    expect(script).toContain(`--member deepprime:$${shellVarForStep(baseA.id)}`)
    expect(script).toContain(`--member pridict2:$${shellVarForStep(baseB.id)}`)
    expect(script).toContain(`${shellVarForStep(baseA.id)}="$(extract_weights_id`)
  })

  it('rejects deep ensemble with mixed architectures', () => {
    const baseA = withFilters(createPipelineStep('train', 0))
    baseA.modelName = 'deepprime'
    const baseB = withFilters(createPipelineStep('train', 1))
    baseB.modelName = 'pridict2'
    const ensemble = withFilters(createPipelineStep('ensemble', 2))
    ensemble.ensembleKind = 'deep'
    ensemble.members = [
      { source: 'step', stepId: baseA.id, memberWeight: '1' },
      { source: 'step', stepId: baseB.id, memberWeight: '1' },
    ]
    expect(validatePipeline([baseA, baseB, ensemble])).toMatch(/one model architecture/)
  })
})
