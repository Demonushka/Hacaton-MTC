const EXAMPLES = [
  "Как подобрать оборудование для моего объекта?",
  "Какие решения подойдут для мониторинга энергопотребления?",
  "Помогите подобрать продукты Energytool",
];

export default function WelcomeScreen({ onPick, disabled }) {
  return (
    <div className="welcome">
      <p className="welcome-kicker">Energytool</p>
      <h1>Умный помощник Energytool</h1>
      <p className="welcome-lead">
        Опишите задачу своими словами. Помощник уточнит детали, подберёт решение по базе знаний
        и при необходимости подготовит заявку для специалиста.
      </p>
      <div className="welcome-cards">
        {EXAMPLES.map((example) => (
          <button key={example} type="button" disabled={disabled} onClick={() => onPick(example)}>
            {example}
          </button>
        ))}
      </div>
    </div>
  );
}
