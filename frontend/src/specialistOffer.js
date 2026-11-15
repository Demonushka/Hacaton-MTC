const DEAD_END =
  /не получилось|не буду предполагать|подбор документов ещё не подключён|техническ\w+ ошибк|не могу|нет данных|нет информации|нет сведений|не нашёл|не найден|в базе знаний нет|в материалах нет|во фрагментах нет/i;

const HANDOFF =
  /связ[а-яё]{2,12}[^.?\n]{0,80}специалист|передам[а-яё]*\s+специалист|передать[^.?\n]{0,40}специалист|оставь[а-яё]*\s+заявк|оставь[а-яё]*\s+контакт|оставь[а-яё]*\s+фио/i;

const ACCEPTANCE =
  /^(?:да|давай(?:те)?|хорошо|ок(?:ей)?|хочу|согласен|согласна|свяжите)(?:\s|[.!,]|$)/i;

export function offerMode(content) {
  const text = String(content || "").trim();
  if (!text) {
    return "quiet";
  }
  if (DEAD_END.test(text) || HANDOFF.test(text)) {
    return "force";
  }
  return "quiet";
}

export function leadPrompt(messages) {
  let latestIndex = -1;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role === "assistant") {
      latestIndex = index;
      break;
    }
  }
  if (latestIndex < 0) {
    return null;
  }
  const latest = messages[latestIndex];
  const text = String(latest.content || "");
  if (DEAD_END.test(text)) {
    return { id: latest.id, reason: "dead-end" };
  }
  if (HANDOFF.test(text)) {
    return { id: latest.id, reason: "handoff" };
  }
  const user = [...messages.slice(0, latestIndex)].reverse().find((message) => message.role === "user");
  const earlier = [...messages.slice(0, latestIndex)].reverse().find((message) => message.role === "assistant");
  if (
    user &&
    ACCEPTANCE.test(String(user.content || "").trim()) &&
    earlier &&
    HANDOFF.test(String(earlier.content || ""))
  ) {
    return { id: latest.id, reason: "accepted" };
  }
  return null;
}
