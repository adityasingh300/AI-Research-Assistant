import { useEffect, useState } from "react";
import Head from "next/head";
import Link from "next/link";
import axios from "axios";

interface HistoryMessage {
  role: string;
  content: string;
  timestamp: string;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function HistoryPage() {
  const [sessions, setSessions] = useState<string[]>([]);
  const [selectedSession, setSelectedSession] = useState<string>("");
  const [messages, setMessages] = useState<HistoryMessage[]>([]);
  const [loading, setLoading] = useState<boolean>(false);

  const loadSessions = async () => {
    try {
      const res = await axios.get(`${API_BASE}/sessions`);
      const ids: string[] = res.data.sessions || [];
      setSessions(ids);
      if (ids.length > 0 && !selectedSession) {
        setSelectedSession(ids[0]);
      }
    } catch (err) {
      console.error("Failed to fetch sessions:", err);
    }
  };

  const loadHistory = async (sessionId: string) => {
    if (!sessionId) return;
    setLoading(true);
    try {
      const res = await axios.get(`${API_BASE}/sessions/${sessionId}/history`);
      setMessages(res.data.messages || []);
    } catch (err) {
      console.error("Failed to fetch session history:", err);
      setMessages([]);
    } finally {
      setLoading(false);
    }
  };

  const deleteSession = async (sessionId: string) => {
    try {
      await axios.delete(`${API_BASE}/sessions/${sessionId}`);
      setSelectedSession("");
      setMessages([]);
      await loadSessions();
    } catch (err) {
      console.error("Failed to delete session:", err);
    }
  };

  useEffect(() => {
    loadSessions();
  }, []);

  useEffect(() => {
    if (selectedSession) {
      loadHistory(selectedSession);
    }
  }, [selectedSession]);

  return (
    <>
      <Head>
        <title>Conversation History — AI Research Assistant</title>
      </Head>
      <div className="min-h-screen bg-slate-950 p-6 text-slate-100">
        <div className="mx-auto max-w-5xl">
          <div className="mb-6 flex items-center justify-between">
            <h1 className="text-2xl font-bold">Conversation History</h1>
            <Link
              href="/"
              className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500"
            >
              ← Back to Chat
            </Link>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
            <aside className="rounded-xl border border-slate-800 bg-slate-900 p-4">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-400">
                Sessions ({sessions.length})
              </h2>
              {sessions.length === 0 ? (
                <p className="text-sm text-slate-400">No saved sessions yet.</p>
              ) : (
                <ul className="space-y-2">
                  {sessions.map((id) => (
                    <li key={id} className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedSession(id)}
                        className={`flex-1 truncate rounded-lg px-3 py-2 text-left text-xs ${
                          id === selectedSession
                            ? "bg-sky-600/25 text-sky-300 border border-sky-500/40"
                            : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                      >
                        {id}
                      </button>
                      <button
                        type="button"
                        onClick={() => deleteSession(id)}
                        className="rounded-md bg-rose-600/20 px-2 py-1 text-xs text-rose-300 hover:bg-rose-600/40"
                      >
                        Delete
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </aside>

            <section className="md:col-span-2 rounded-xl border border-slate-800 bg-slate-900 p-4">
              <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-400">
                Transcript {selectedSession ? `(${selectedSession})` : ""}
              </h2>
              {loading ? (
                <p className="text-sm text-slate-400">Loading transcript...</p>
              ) : messages.length === 0 ? (
                <p className="text-sm text-slate-400">
                  Select a session to view past research questions and agent responses.
                </p>
              ) : (
                <div className="space-y-3">
                  {messages.map((msg, idx) => (
                    <div
                      key={idx}
                      className={`rounded-lg border p-3 text-sm ${
                        msg.role === "user"
                          ? "border-sky-500/30 bg-sky-950/30"
                          : "border-slate-700 bg-slate-800/70"
                      }`}
                    >
                      <div className="mb-1 flex justify-between text-xs text-slate-400">
                        <span className="font-semibold uppercase">{msg.role}</span>
                        <span>{new Date(msg.timestamp).toLocaleString()}</span>
                      </div>
                      <p className="whitespace-pre-wrap text-slate-100">{msg.content}</p>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    </>
  );
}
