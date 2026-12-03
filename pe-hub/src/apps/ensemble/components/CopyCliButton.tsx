import { useState } from 'react'
import { Check, Terminal } from 'lucide-react'
import clsx from 'clsx'

interface CopyCliButtonProps {
  /** Build the command text at click time so it always matches current form state. */
  getText: () => string | Promise<string>
  disabled?: boolean
  className?: string
  label?: string
}

export default function CopyCliButton({
  getText,
  disabled,
  className,
  label = 'Copy CLI',
}: CopyCliButtonProps) {
  const [copied, setCopied] = useState(false)
  const [busy, setBusy] = useState(false)

  const handleClick = async () => {
    if (disabled || busy) return
    setBusy(true)
    try {
      const text = await getText()
      if (!text.trim()) return
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } finally {
      setBusy(false)
    }
  }

  return (
    <button
      type="button"
      onClick={() => void handleClick()}
      disabled={disabled || busy}
      className={clsx(
        'w-full border border-line hover:bg-surface-raised disabled:opacity-50 text-ink font-semibold py-2 px-4 rounded-lg flex items-center justify-center gap-2',
        className
      )}
    >
      {copied ? <Check className="w-4 h-4 text-emerald-700" /> : <Terminal className="w-4 h-4" />}
      {copied ? 'Copied' : label}
    </button>
  )
}
