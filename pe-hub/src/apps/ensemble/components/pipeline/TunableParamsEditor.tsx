import { useEffect, useState } from 'react'
import clsx from 'clsx'
import type { TunableParamOverride, TunableParamSpec } from '@apps/ensemble/services/api'

function NumericBoundInput({
  label,
  value,
  min,
  max,
  step,
  onCommit,
}: {
  label: string
  value: number
  min?: number
  max?: number
  step?: number
  onCommit: (next: number) => void
}) {
  const [text, setText] = useState(String(value))

  useEffect(() => {
    setText(String(value))
  }, [value])

  const commit = (raw: string) => {
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) {
      setText(String(value))
      return
    }
    onCommit(parsed)
  }

  return (
    <label className="block text-[10px] text-ink-faint">
      {label}
      <input
        type="number"
        min={min}
        max={max}
        step={step ?? 'any'}
        value={text}
        onChange={(event) => {
          const nextText = event.target.value
          setText(nextText)
          const parsed = Number(nextText)
          if (
            nextText.trim() !== '' &&
            Number.isFinite(parsed) &&
            (min === undefined || parsed >= min) &&
            (max === undefined || parsed <= max)
          ) {
            onCommit(parsed)
          }
        }}
        onBlur={(event) => commit(event.target.value)}
        className="mt-0.5 w-full rounded border border-line-strong px-2 py-1 text-xs text-ink"
      />
    </label>
  )
}

function formatNumber(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return ''
  if (value === 0) return '0'
  const abs = Math.abs(value)
  if (abs < 1e-3 || abs >= 1e5) {
    return value.toExponential(0)
  }
  return String(value)
}

function defaultOverrideFor(spec: TunableParamSpec): TunableParamOverride {
  if (spec.kind === 'categorical') {
    return {
      enabled: true,
      choices: [...(spec.default_choices ?? [])],
    }
  }
  return {
    enabled: true,
    low: spec.default_low,
    high: spec.default_high,
    ...(spec.kind === 'float' ? { log: Boolean(spec.log) } : {}),
  }
}

function clampNumeric(value: number, spec: TunableParamSpec): number {
  let next = value
  if (spec.min_limit !== undefined && next < spec.min_limit) next = spec.min_limit
  if (spec.max_limit !== undefined && next > spec.max_limit) next = spec.max_limit
  if (spec.kind === 'int') next = Math.round(next)
  return next
}

interface TunableParamsEditorProps {
  title: string
  subtitle?: string
  specs: TunableParamSpec[]
  overrides: Record<string, TunableParamOverride>
  onChange: (next: Record<string, TunableParamOverride>) => void
  emptyMessage?: string
}

export default function TunableParamsEditor({
  title,
  subtitle,
  specs,
  overrides,
  onChange,
  emptyMessage,
}: TunableParamsEditorProps) {
  const patchParam = (spec: TunableParamSpec, nextOverride: TunableParamOverride) => {
    onChange({
      ...overrides,
      [spec.name]: nextOverride,
    })
  }

  return (
    <div className="space-y-2 rounded-lg border border-line bg-canvas p-2.5">
      <div>
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-ink-muted">{title}</h4>
          {specs.length > 0 && (
            <span className="text-[11px] text-ink-faint">
              {specs.filter((s) => overrides[s.name]?.enabled !== false).length}/{specs.length} active
            </span>
          )}
        </div>
        {subtitle && <p className="text-[11px] text-ink-faint mt-0.5">{subtitle}</p>}
      </div>

      {specs.length === 0 ? (
        <p className="text-xs text-ink-faint">{emptyMessage ?? 'No tunable parameters.'}</p>
      ) : (
        <div className="space-y-2.5">
          {specs.map((spec) => {
            const current = overrides[spec.name]
            const enabled = current ? current.enabled : true

            if (spec.kind === 'categorical') {
              const allowed = spec.allowed_choices ?? spec.default_choices ?? []
              const selected = current?.choices ?? spec.default_choices ?? []

              const toggleChoice = (choice: number | string) => {
                const exists = selected.includes(choice)
                if (exists && selected.length <= 1) return
                const nextChoices = exists
                  ? selected.filter((item) => item !== choice)
                  : allowed.filter((item) => item === choice || selected.includes(item))
                patchParam(spec, {
                  enabled: true,
                  choices: nextChoices,
                })
              }

              return (
                <div
                  key={spec.name}
                  className="rounded-md border border-line bg-surface p-2 space-y-1.5"
                >
                  <label className="flex items-center justify-between gap-2 text-xs font-medium text-ink cursor-pointer">
                    <span className="flex items-center gap-1.5">
                      <input
                        type="checkbox"
                        checked={enabled}
                        onChange={(event) => {
                          const base = current ?? defaultOverrideFor(spec)
                          patchParam(spec, { ...base, enabled: event.target.checked })
                        }}
                      />
                      <span title={spec.description}>{spec.label}</span>
                    </span>
                    <span className="text-[10px] text-ink-faint font-normal">choices</span>
                  </label>

                  {enabled && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {allowed.map((choice) => {
                        const active = selected.includes(choice)
                        return (
                          <button
                            key={String(choice)}
                            type="button"
                            onClick={() => toggleChoice(choice)}
                            className={clsx(
                              'rounded px-2 py-0.5 text-[11px] border transition-colors',
                              active
                                ? 'border-primary-500 bg-primary-500/15 text-ink font-medium'
                                : 'border-line bg-canvas text-ink-faint hover:text-ink-muted'
                            )}
                          >
                            {String(choice)}
                          </button>
                        )
                      })}
                    </div>
                  )}
                </div>
              )
            }

            const low = current?.low ?? spec.default_low ?? 0
            const high = current?.high ?? spec.default_high ?? 1
            const log = current?.log ?? Boolean(spec.log)

            const updateBound = (bound: 'low' | 'high', parsed: number) => {
              const clamped = clampNumeric(parsed, spec)
              const nextLow = bound === 'low' ? clamped : Math.min(low, clamped)
              const nextHigh = bound === 'high' ? clamped : Math.max(high, clamped)
              patchParam(spec, {
                enabled: true,
                low: nextLow,
                high: nextHigh,
                ...(spec.kind === 'float' ? { log } : {}),
              })
            }

            return (
              <div
                key={spec.name}
                className="rounded-md border border-line bg-surface p-2 space-y-1.5"
              >
                <label className="flex items-center justify-between gap-2 text-xs font-medium text-ink cursor-pointer">
                  <span className="flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={enabled}
                      onChange={(event) => {
                        const base = current ?? defaultOverrideFor(spec)
                        patchParam(spec, { ...base, enabled: event.target.checked })
                      }}
                    />
                    <span title={spec.description}>{spec.label}</span>
                  </span>
                  {spec.kind === 'float' && log && (
                    <span className="text-[10px] rounded bg-canvas border border-line px-1.5 py-0.5 text-ink-faint font-normal">
                      log
                    </span>
                  )}
                </label>

                {enabled && (
                  <>
                    <div className="grid grid-cols-2 gap-1.5">
                      <NumericBoundInput
                        label="Min"
                        value={low}
                        min={spec.min_limit}
                        max={spec.max_limit}
                        step={spec.step}
                        onCommit={(val) => updateBound('low', val)}
                      />
                      <NumericBoundInput
                        label="Max"
                        value={high}
                        min={spec.min_limit}
                        max={spec.max_limit}
                        step={spec.step}
                        onCommit={(val) => updateBound('high', val)}
                      />
                    </div>
                    <p className="text-[10px] text-ink-faint">
                      Limit: {formatNumber(spec.min_limit)} – {formatNumber(spec.max_limit)}
                    </p>
                  </>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
