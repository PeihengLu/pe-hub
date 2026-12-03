import { describe, expect, it } from 'vitest'
import {
  ARC_PROTOCOL,
  CONDITIONS,
  SCRATCH_MODEL_IDS,
  protocolMatchesRecorded,
  protocolSeeds,
} from '@apps/ensemble/experiments/catalog'
import {
  buildMatrix,
  filledCellCount,
  recordedRunCount,
  sampleStdev,
  type ExperimentSpec,
} from '@apps/ensemble/experiments/matrix'
import { parseSavedDesigns } from '@apps/ensemble/experiments/storage'

const arcSpec: ExperimentSpec = {
  id: 'arc',
  name: 'ARC',
  modelIds: [...SCRATCH_MODEL_IDS],
  conditionIds: CONDITIONS.map((condition) => condition.id),
  protocol: { ...ARC_PROTOCOL },
  source: 'recorded',
}

describe('recorded scratch matrix', () => {
  it('loads one row per model, condition, and seed', () => {
    expect(recordedRunCount()).toBe(135)
    const cells = buildMatrix(arcSpec)
    expect(cells).toHaveLength(45)
    expect(filledCellCount(cells)).toBe(45)
    expect(cells.every((cell) => cell.points.length === 3)).toBe(true)
  })

  it('averages DeepPrime DeepPE Pearson with a sample standard deviation', () => {
    const cell = buildMatrix(arcSpec).find(
      (entry) => entry.modelId === 'deepprime' && entry.conditionId === 'deeppe-pooled'
    )
    const values = cell?.points.map((point) => point.pearson) ?? []
    expect(values).toEqual([
      0.7456406268845903, 0.7525149212722985, 0.7733404547742971,
    ])
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length
    expect(cell?.pearson?.mean).toBeCloseTo(mean, 10)
    expect(cell?.pearson?.std).toBeCloseTo(sampleStdev(values), 10)
    expect(cell?.pearson?.n).toBe(3)
  })

  it('leaves metrics empty when the protocol is not the recorded ARC run', () => {
    const cells = buildMatrix({
      ...arcSpec,
      protocol: { ...ARC_PROTOCOL, nTrials: 20 },
    })
    expect(filledCellCount(cells)).toBe(0)
    expect(protocolSeeds(ARC_PROTOCOL)).toEqual([42, 43, 44])
    expect(protocolMatchesRecorded({ ...ARC_PROTOCOL, nSeeds: 2 })).toBe(false)
  })

  it('keeps crispAIPE cells blank because that matrix is stored separately', () => {
    const cells = buildMatrix({
      ...arcSpec,
      modelIds: ['pe_uncert'],
      conditionIds: ['pridict1-library1'],
    })
    expect(cells).toHaveLength(1)
    expect(cells[0]?.points).toEqual([])
    expect(cells[0]?.pearson).toBeNull()
  })
})

describe('parseSavedDesigns', () => {
  it('drops malformed entries', () => {
    const raw = JSON.stringify([
      {
        id: 'design-1',
        name: 'Library 1 only',
        modelIds: ['oped'],
        conditionIds: ['pridict1-library1'],
        protocol: { ...ARC_PROTOCOL },
      },
      { id: 3, name: 'bad' },
    ])
    expect(parseSavedDesigns(raw)).toHaveLength(1)
    expect(parseSavedDesigns('not json')).toEqual([])
    expect(parseSavedDesigns(null)).toEqual([])
  })
})
