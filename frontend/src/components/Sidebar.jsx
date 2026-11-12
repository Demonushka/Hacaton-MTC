import { SearchIcon } from "./BrandMarks";

const GROUP_ORDER = ["Сегодня", "Вчера", "Ранее"];

function groupName(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "Ранее";
  }
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const start = new Date(date.getFullYear(), date.getMonth(), date.getDate());
  const days = Math.round((startToday - start) / 86400000);
  if (days <= 0) {
    return "Сегодня";
  }
  if (days === 1) {
    return "Вчера";
  }
  return "Ранее";
}

function sessionTitle(session) {
  const title = (session.preview || "").trim();
  return title || "Новый диалог";
}

export default function Sidebar({
  sessions,
  activeId,
  query,
  onQuery,
  onCreate,
  onOpen,
}) {
  const needle = query.trim().toLowerCase();
  const visible = sessions.filter((session) => sessionTitle(session).toLowerCase().includes(needle));
  const groups = new Map(GROUP_ORDER.map((name) => [name, []]));
  visible.forEach((session) => {
    groups.get(groupName(session.updated_at)).push(session);
  });

  return (
    <aside className="sidebar">
      <button className="new-dialog" type="button" onClick={onCreate}>+ Новый диалог</button>
      <label className="history-search">
        <SearchIcon />
        <input
          value={query}
          placeholder="Поиск по диалогам"
          aria-label="Поиск по диалогам"
          onChange={(event) => onQuery(event.target.value)}
        />
      </label>
      <div className="history-scroll">
        {visible.length === 0 ? <p className="history-empty">Диалоги не найдены</p> : null}
        {GROUP_ORDER.map((name) => {
          const items = groups.get(name);
          if (!items.length) {
            return null;
          }
          return (
            <section key={name}>
              <h2>{name}</h2>
              <ul>
                {items.map((session) => (
                  <li key={session.id}>
                    <button
                      type="button"
                      className={session.id === activeId ? "active" : ""}
                      onClick={() => onOpen(session.id)}
                    >
                      {sessionTitle(session)}
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          );
        })}
      </div>
    </aside>
  );
}
