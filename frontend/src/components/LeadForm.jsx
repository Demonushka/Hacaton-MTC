export default function LeadForm({ contact, onChange, onSubmit, disabled, summary, error }) {
  function update(field) {
    return (event) => onChange({ ...contact, [field]: event.target.value });
  }

  return (
    <form className="lead-form" onSubmit={onSubmit}>
      <p className="message-role">Energytool</p>
      <h2>Передать диалог специалисту</h2>
      <p>Оставьте ФИО, телефон и компанию. К заявке приложится резюме этого разговора.</p>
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
