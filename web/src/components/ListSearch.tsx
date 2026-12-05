import { Search, X } from 'lucide-react';
import { useRef } from 'react';

const normalize = (text: string) => text.trim().toLowerCase().replaceAll('ё', 'е');

export function matchesSearch(item: { name: string; season?: string }, query: string) {
  const words = normalize(query).split(/\s+/);
  const text = normalize(`${item.name} ${item.season ?? ''}`);
  return words.every((word) => text.includes(word));
}

export function ListSearch({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="list-search">
      <Search aria-hidden="true" />
      <input
        type="search"
        aria-label={label}
        ref={input}
        placeholder={label}
        value={value}
        onChange={(event) => onChange(event.currentTarget.value)}
      />
      {value && (
        <button
          className="icon-button"
          type="button"
          aria-label="Очистить поиск"
          onClick={() => {
            onChange('');
            input.current?.focus();
          }}
        >
          <X aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
