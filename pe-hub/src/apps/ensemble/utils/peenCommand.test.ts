import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import type {
  EnsembleRequest,
  EvaluationRequest,
  TrainingRequest,
} from '@apps/ensemble/services/api'
import {
  ensembleRequestToPeen,
  evaluationRequestToPeen,
  shellQuote,
  trainingRequestToPeen,
} from '@apps/ensemble/utils/peenCommand'

const fixturePath = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../../../../../packages/pe-common/tests/fixtures/ui_cli_request.json'
)
const fixture = JSON.parse(readFileSync(fixturePath, 'utf8')) as {
  payloads: {
    training: TrainingRequest
    evaluation: EvaluationRequest
    ensemble: EnsembleRequest
  }
}

describe('shellQuote', () => {
  it('quotes ordinary strings', () => {
    expect(shellQuote(`study=deepprime`)).toBe(`'study=deepprime'`)
    expect(shellQuote(`it's`)).toBe(`'it'\\''s'`)
  })

  it('leaves shell variables unquoted for chaining', () => {
    expect(shellQuote('$STEP_base_WEIGHTS')).toBe('$STEP_base_WEIGHTS')
    expect(shellQuote('deepprime:$STEP_base_WEIGHTS:1')).toBe(
      'deepprime:$STEP_base_WEIGHTS:1'
    )
  })
})

describe('peenCommand lockstep fixture', () => {
  const training = fixture.payloads.training
  const evaluation = fixture.payloads.evaluation
  const ensemble = fixture.payloads.ensemble

  it('emits peen train with merge, filters, and hyperparameter json', () => {
    const cmd = trainingRequestToPeen(training)
    expect(cmd.startsWith('peen train ')).toBe(true)
    expect(cmd).toContain("--model 'deepprime'")
    expect(cmd).toContain(`--dataset-name '${training.dataset_name}'`)
    expect(cmd).toContain("--study 'deepprime'")
    expect(cmd).toContain("--dataset 'library2'")
    expect(cmd).toContain("--edit-type 'sub'")
    expect(cmd).toContain("--edit-type 'ins'")
    expect(cmd).toContain("--edit-length '1'")
    expect(cmd).toContain('--split-strategy holdout_3')
    expect(cmd).toContain('--train-pct 0.5')
    expect(cmd).toContain('--merge')
    expect(cmd).toContain('--no-use-original-fold')
    expect(cmd).toContain("--device 'cpu'")
    expect(cmd).toContain('--hyperparameters-json')
    expect(cmd).toContain('"epochs":1')
  })

  it('emits peen evaluate with --custom-benchmark for UI custom path', () => {
    const cmd = evaluationRequestToPeen(evaluation)
    expect(cmd.startsWith('peen evaluate ')).toBe(true)
    expect(cmd).toContain("--weights 'deepprime__lockstep'")
    expect(cmd).toContain('--custom-benchmark')
    expect(cmd).toContain('--merge')
    expect(cmd).toContain(`--benchmark-name '${evaluation.benchmark_name}'`)
  })

  it('emits peen ensemble with mixed-architecture members', () => {
    const cmd = ensembleRequestToPeen(ensemble)
    expect(cmd.startsWith('peen ensemble ')).toBe(true)
    expect(cmd).toContain("--member 'deepprime:deepprime__lockstep:1'")
    expect(cmd).toContain("--member 'pridict2:pridict2__lockstep:3'")
    expect(cmd).toContain('--combine weighted_mean')
    expect(cmd).toContain('--merge')
  })

  it('uses --pretrained-weights and strips those keys from json', () => {
    const cmd = trainingRequestToPeen({
      ...training,
      hyperparameters: {
        epochs: 2,
        load_pretrained: true,
        weights: 'vendor_base',
      },
    })
    expect(cmd).toContain("--pretrained-weights 'vendor_base'")
    expect(cmd).toContain('"epochs":2')
    expect(cmd).not.toContain('load_pretrained')
    expect(cmd).not.toMatch(/hyperparameters-json '[^']*"weights"/)
  })

  it('omits filters for auto training benchmark evaluate', () => {
    const cmd = evaluationRequestToPeen({
      model_name: 'deepprime',
      weights: 'w1',
      device: 'cpu',
      auto_training_benchmark: true,
    })
    expect(cmd).toBe("peen evaluate --model 'deepprime' --weights 'w1' --device 'cpu'")
  })
})
