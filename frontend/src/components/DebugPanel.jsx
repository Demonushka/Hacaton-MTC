export default function DebugPanel({ open, latencyMs, onToggle }) {
  const latency = latencyMs === null ? "ещё не измерено" : `${latencyMs} мс`;
  return (
    <div className="debug-wrap">
      <button
        className={open ? "debug-toggle active" : "debug-toggle"}
        type="button"
        aria-expanded={open}
        onClick={onToggle}
      >
        Отладка
      </button>
      {open ? (
        <div className="debug-panel">
          <p>Время последнего ответа: {latency}</p>
          <p>Документы показываются под ответами помощника.</p>
        </div>
      ) : null}
    </div>
  );
}
