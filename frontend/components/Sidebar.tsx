'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { listPapers, uploadPaper } from '@/lib/api'

export default function Sidebar() {
  const [papers, setPapers] = useState<string[]>([])
  const [uploading, setUploading] = useState(false)
  const [status, setStatus] = useState<{ ok: boolean; msg: string } | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    try {
      const data = await listPapers()
      setPapers(data.papers)
    } catch {}
  }, [])

  useEffect(() => { refresh() }, [refresh])

  const handleFile = async (file: File) => {
    setUploading(true)
    setStatus(null)
    try {
      const result = await uploadPaper(file)
      setStatus({ ok: true, msg: `Indexed ${result.chunks} chunks` })
      await refresh()
    } catch (e) {
      setStatus({ ok: false, msg: e instanceof Error ? e.message : 'Upload failed' })
    } finally {
      setUploading(false)
    }
  }

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) handleFile(file)
    e.target.value = ''
  }

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    const file = e.dataTransfer.files[0]
    if (file?.name.toLowerCase().endsWith('.pdf')) handleFile(file)
  }

  return (
    <div className="flex flex-col h-full p-3 gap-3">
      {/* Paper list */}
      <div className="flex-1 overflow-y-auto min-h-0">
        <p className="text-xs font-medium text-gray-400 uppercase tracking-wider mb-2">
          Papers
        </p>
        {papers.length === 0 ? (
          <p className="text-xs text-gray-400">No papers indexed yet.</p>
        ) : (
          <ul className="space-y-0.5">
            {papers.map((p) => (
              <li
                key={p}
                title={p}
                className="text-xs text-gray-700 truncate px-2 py-1 rounded hover:bg-gray-100"
              >
                {p.split('/').pop()}
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Upload area */}
      <div className="space-y-2">
        {status && (
          <p className={`text-xs text-center ${status.ok ? 'text-green-600' : 'text-red-500'}`}>
            {status.msg}
          </p>
        )}

        <div
          onDrop={onDrop}
          onDragOver={(e) => e.preventDefault()}
          className="border-2 border-dashed border-gray-200 rounded-lg p-3 text-center hover:border-gray-400 transition-colors"
        >
          <p className="text-xs text-gray-400 mb-2">Drop a PDF here or</p>
          <input ref={inputRef} type="file" accept=".pdf" className="hidden" onChange={onFileChange} />
          <button
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
            className="text-xs px-3 py-1.5 bg-gray-900 text-white rounded-md hover:bg-gray-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {uploading ? 'Indexing…' : 'Choose PDF'}
          </button>
        </div>
      </div>
    </div>
  )
}
