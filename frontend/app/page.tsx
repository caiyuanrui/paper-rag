import Chat from '@/components/Chat'
import Sidebar from '@/components/Sidebar'

export default function Home() {
  return (
    <div className="flex h-screen overflow-hidden">
      <aside className="w-60 flex-shrink-0 flex flex-col border-r border-gray-200">
        <div className="px-4 py-3 border-b border-gray-200">
          <h1 className="font-semibold text-gray-900">paper-rag</h1>
        </div>
        <div className="flex-1 min-h-0">
          <Sidebar />
        </div>
      </aside>

      <main className="flex-1 flex flex-col min-w-0">
        <Chat />
      </main>
    </div>
  )
}
