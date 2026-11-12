import { MtsMark } from "./BrandMarks";

export default function InfoPanel() {
  return (
    <aside className="info-panel">
      <div className="info-card">
        <MtsMark />
        <h2>Консультант на сайте</h2>
        <ul>
          <li>Уточняет задачу, если описания недостаточно.</li>
          <li>Опирается на базу знаний Energytool и не достраивает факты сам.</li>
          <li>Передаёт специалисту контакты и резюме диалога.</li>
        </ul>
      </div>
    </aside>
  );
}
