import { useEffect, useRef } from "react";
import { SendIcon } from "./BrandMarks";

export default function MessageInput({ value, onChange, onSubmit, disabled }) {
  const field = useRef(null);

  useEffect(() => {
    const node = field.current;
    if (!node) {
      return;
    }
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 160)}px`;
  }, [value]);

  function submit(event) {
    event?.preventDefault();
    if (!disabled) {
      onSubmit();
    }
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <textarea
        ref={field}
        rows={1}
        value={value}
        aria-label="Сообщение"
        placeholder="Задайте свой вопрос"
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <button type="submit" aria-label="Отправить сообщение" disabled={disabled || !value.trim()}>
        <SendIcon />
      </button>
    </form>
  );
}
