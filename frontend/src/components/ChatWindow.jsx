import { useEffect, useRef, useState } from "react";
import LeadForm from "./LeadForm";
import MessageBubble from "./MessageBubble";
import MessageInput from "./MessageInput";
import WelcomeScreen from "./WelcomeScreen";
import { leadPrompt } from "../specialistOffer";

export default function ChatWindow({
  messages,
  draft,
  onDraft,
  onSend,
  busy,
  error,
  contact,
  onContact,
  onSubmitLead,
  leadDisabled,
  summary,
  leadError,
}) {
  const scroll = useRef(null);
  const [openedId, setOpenedId] = useState(null);
  const hasMessages = messages.length > 0;
  const latestAssistant = [...messages].reverse().find((message) => message.role === "assistant");
  const forced = leadPrompt(messages);
  const forcedId = forced?.id ?? null;
  const activeLeadId = forcedId ?? openedId;

  useEffect(() => {
    setOpenedId(null);
  }, [latestAssistant?.id]);

  useEffect(() => {
    const node = scroll.current;
    if (node) {
      node.scrollTop = node.scrollHeight;
    }
  }, [messages, busy, summary, leadError, activeLeadId]);

  return (
    <section className="chat-column">
      <div className="chat-scroll" ref={scroll}>
        {hasMessages ? (
          <div className="thread">
            {messages.map((message) => {
              const assistant = message.role === "assistant";
              const showLead = assistant && !busy && message.id === activeLeadId;
              return (
                <div key={message.id} className={`turn ${message.role}`}>
                  <div className="turn-message">
                    <MessageBubble message={message} />
                    {assistant && !showLead ? (
                      <button type="button" className="lead-peek" onClick={() => setOpenedId(message.id)}>
                        Специалист
                      </button>
                    ) : null}
                  </div>
                  {showLead ? (
                    <LeadForm
                      contact={contact}
                      onChange={onContact}
                      onSubmit={onSubmitLead}
                      disabled={leadDisabled}
                      summary={summary}
                      error={leadError}
                      reason={message.id === forcedId ? forced.reason : ""}
                    />
                  ) : null}
                </div>
              );
            })}
            {busy ? <p className="typing">Готовим ответ…</p> : null}
          </div>
        ) : (
          <WelcomeScreen disabled={busy} onPick={onSend} />
        )}
      </div>
      <div className="composer-dock">
        <MessageInput value={draft} onChange={onDraft} onSubmit={() => onSend()} disabled={busy} />
        {error ? <p className="form-error">{error}</p> : null}
      </div>
    </section>
  );
}
