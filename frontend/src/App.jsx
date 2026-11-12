import { useEffect, useState } from "react";
import { request } from "./api";
import ChatWindow from "./components/ChatWindow";
import Header from "./components/Header";
import InfoPanel from "./components/InfoPanel";
import Sidebar from "./components/Sidebar";

const EMPTY_CONTACT = { full_name: "", phone: "", company: "" };

export default function App() {
  const [sessions, setSessions] = useState([]);
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [query, setQuery] = useState("");
  const [contact, setContact] = useState(EMPTY_CONTACT);
  const [summary, setSummary] = useState("");
  const [chatError, setChatError] = useState("");
  const [leadError, setLeadError] = useState("");
  const [sending, setSending] = useState(false);
  const [saving, setSaving] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  async function refreshSessions() {
    const list = await request("/api/sessions");
    setSessions(list);
    return list;
  }

  async function openSession(id) {
    const detail = await request(`/api/sessions/${id}`);
    setSessionId(id);
    setMessages(detail.messages);
    setContact(EMPTY_CONTACT);
    setSummary("");
    setLeadError("");
    setChatError("");
    setSidebarOpen(false);
  }

  async function startSession() {
    const created = await request("/api/sessions", { method: "POST" });
    await refreshSessions();
    await openSession(created.id);
  }

  useEffect(() => {
    startSession().catch((exc) => setChatError(exc.message));
  }, []);

  async function send(preset) {
    const message = String(preset ?? draft).trim();
    if (!message || !sessionId || sending) {
      return;
    }
    setSending(true);
    setChatError("");
    setDraft("");
    setMessages((current) => [
      ...current,
      { id: `local-${Date.now()}`, role: "user", content: message, sources: [] },
    ]);
    try {
      const result = await request("/api/chat", {
        method: "POST",
        body: JSON.stringify({ session_id: sessionId, message, debug: false }),
      });
      const detail = await request(`/api/sessions/${result.session_id}`);
      setMessages(detail.messages);
      await refreshSessions();
    } catch (exc) {
      setChatError(exc.message);
      setMessages((current) => current.filter((item) => !String(item.id).startsWith("local-")));
    } finally {
      setSending(false);
    }
  }

  async function submitLead(event) {
    event.preventDefault();
    if (!sessionId || saving) {
      return;
    }
    setSaving(true);
    setLeadError("");
    try {
      const lead = await request("/api/leads", {
        method: "POST",
        body: JSON.stringify({ session_id: sessionId, ...contact }),
      });
      setSummary(lead.summary);
    } catch (exc) {
      setLeadError(exc.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="shell">
      <Header onMenu={() => setSidebarOpen(true)} />
      <div className="workspace">
        <div className={sidebarOpen ? "sidebar-slot open" : "sidebar-slot"}>
          <button className="sidebar-backdrop" type="button" aria-label="Закрыть список диалогов" onClick={() => setSidebarOpen(false)} />
          <Sidebar
            sessions={sessions}
            activeId={sessionId}
            query={query}
            onQuery={setQuery}
            onCreate={() => startSession().catch((exc) => setChatError(exc.message))}
            onOpen={(id) => openSession(id).catch((exc) => setChatError(exc.message))}
          />
        </div>
        <ChatWindow
          messages={messages}
          draft={draft}
          onDraft={setDraft}
          onSend={send}
          busy={sending}
          error={chatError}
          contact={contact}
          onContact={setContact}
          onSubmitLead={submitLead}
          leadDisabled={saving || !sessionId}
          summary={summary}
          leadError={leadError}
        />
        <InfoPanel />
      </div>
    </div>
  );
}
