import MarkdownText from "./MarkdownText";

export default function MessageBubble({ message, showSources }) {
  const isUser = message.role === "user";
  return (
    <article className={`message ${isUser ? "user" : "assistant"}`}>
      <p className="message-role">{isUser ? "Вы" : "Energytool"}</p>
      {isUser ? <p className="message-plain">{message.content}</p> : <MarkdownText text={message.content} />}
      {showSources && !isUser ? <SourceList sources={message.sources || []} /> : null}
    </article>
  );
}

function SourceList({ sources }) {
  if (!sources.length) {
    return <p className="sources">Документы базы не использовались</p>;
  }
  return (
    <ul className="sources">
      {sources.map((source, index) => (
        <li key={`${source.document}-${index}`}>
          <span>{source.document || "Документ"}</span>
          {source.snippet ? <small>{source.snippet}</small> : null}
        </li>
      ))}
    </ul>
  );
}
