import { describe, expect, it } from 'vitest'
import { createNodeData, nextBlockIndex } from '@apps/ensemble/utils/pipelineGraphTypes'

describe('nextBlockIndex', () => {
  it('starts each block type at 1', () => {
    expect(nextBlockIndex('data', [])).toBe(0)
    expect(createNodeData('data', nextBlockIndex('data', [])).label).toBe('Data 1')
  })

  it('ignores blocks of other types', () => {
    const index = nextBlockIndex('data', ['Model 1', 'Train 2'])
    expect(createNodeData('data', index).label).toBe('Data 1')
  })

  it('uses the lowest free number for that type', () => {
    expect(nextBlockIndex('data', ['Data 1', 'Data 3'])).toBe(1)
    expect(createNodeData('data', nextBlockIndex('data', ['Data 1', 'Data 2'])).label).toBe(
      'Data 3'
    )
  })

  it('keeps fine-tune labels on their own sequence', () => {
    expect(createNodeData('fine_tune', nextBlockIndex('fine_tune', ['Tune 1'])).label).toBe(
      'Fine-tune 1'
    )
  })
})
