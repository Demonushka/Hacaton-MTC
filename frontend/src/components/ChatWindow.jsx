import { useEffect, useRef } from "react";
import LeadForm from "./LeadForm";
import MessageBubble from "./MessageBubble";
import MessageInput from "./MessageInput";
import WelcomeScreen from "./WelcomeScreen";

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
  const hasMessages = messages.length > 0;

  useEffect(() => {
    const node = scroll.current;
    if (node) {
      node.scrollTop = node.scrollHeight;
    }
  }, [messages, busy, summary, leadError]);

  return (
    <section className="chat-column">
      <div className="chat-scroll" ref={scroll}>
        {hasMessages ? (
          <div className="thread">
            {messages.map((message) => (
              <MessageBubble key={message.id} message={message} />
            ))}
            {busy ? <p className="typing">Готовим ответ…</p> : null}
            {busy ? null : (
              <LeadForm
                contact={contact}
                onChange={onContact}
                onSubmit={onSubmitLead}
                disabled={leadDisabled}
                summary={summary}
                error={leadError}
              />
            )}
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
