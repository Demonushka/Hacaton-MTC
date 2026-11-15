const LEAD_COPY = {
  "dead-end": {
    title: "Нужна помощь специалиста",
    text: "В базе нет нужного факта, поэтому ответ дальше не собрать. Оставьте контакты, и специалист продолжит этот диалог.",
  },
  handoff: {
    title: "Связь со специалистом",
    text: "Консультант предложил связать вас со специалистом. Оставьте ФИО, телефон и компанию.",
  },
  accepted: {
    title: "Связь со специалистом",
    text: "Оставьте ФИО, телефон и компанию, и специалист продолжит этот диалог.",
  },
};

export default function LeadForm({ contact, onChange, onSubmit, disabled, summary, error, reason }) {
  function update(field) {
    return (event) => onChange({ ...contact, [field]: event.target.value });
  }
  const copy = LEAD_COPY[reason] || {
    title: "Передать диалог специалисту",
    text: "Оставьте ФИО, телефон и компанию. К заявке приложится резюме этого разговора.",
  };

  return (
    <form className="lead-form" onSubmit={onSubmit}>
      <h2>{copy.title}</h2>
      <p>{copy.text}</p>
      <label>
        ФИО
        <input aria-label="ФИО" required value={contact.full_name} onChange={update("full_name")} />
      </label>
      <label>
        Телефон
        <input aria-label="Телефон" required value={contact.phone} onChange={update("phone")} />
      </label>
      <label>
        Компания
        <input aria-label="Компания" required value={contact.company} onChange={update("company")} />
      </label>
      <button
        type="submit"
        disabled={disabled || !contact.full_name.trim() || !contact.phone.trim() || !contact.company.trim()}
      >
        Отправить заявку
      </button>
      {summary ? <pre className="lead-summary">{summary}</pre> : null}
      {error ? <p className="form-error">{error}</p> : null}
    </form>
  );
}
