import { Monitor, Moon, Sun } from 'lucide-react';
import { createContext, useContext, useEffect, useLayoutEffect, useState } from 'react';
import { Outlet } from 'react-router-dom';
import { useMedia } from './useMedia';
import './theme.css';

const modes = {
  system: { label: 'Как в системе', icon: Monitor },
  light: { label: 'Светлая', icon: Sun },
  dark: { label: 'Тёмная', icon: Moon },
};
type Mode = keyof typeof modes;

const preferenceKey = 'ai-football.theme';
const legacyKeys = ['ai-football.viewer.theme', 'ai-football.cabinet.theme'];

function readMode(): Mode {
  try {
    for (const key of [preferenceKey, ...legacyKeys]) {
      const mode = localStorage.getItem(key);
      if (mode === 'light' || mode === 'dark' || mode === 'system') return mode;
    }
  } catch {
    // В приватном режиме хранилище может быть недоступно.
  }
  return 'system';
}

function saveMode(mode: Mode) {
  if (mode === 'system') localStorage.removeItem(preferenceKey);
  else localStorage.setItem(preferenceKey, mode);
}

const ThemeContext = createContext<{
  mode: Mode;
  dark: boolean;
  choose: (mode: Mode) => void;
}>({ mode: 'system', dark: false, choose: () => {} });

export function ThemeLayout() {
  const systemDark = useMedia('(prefers-color-scheme: dark)');
  const [mode, setMode] = useState<Mode>(readMode);
  const dark = mode === 'system' ? systemDark : mode === 'dark';
  // Модальные окна и меню могут монтироваться в body вне текущей страницы.
  useLayoutEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = dark ? 'dark' : 'light';
    return () => {
      delete root.dataset.theme;
    };
  }, [dark]);

  useEffect(() => {
    try {
      // Переносим прежний выбор зрителя или, если его нет, выбор из кабинетов.
      if (legacyKeys.some((key) => localStorage.getItem(key) !== null)) {
        saveMode(readMode());
        for (const key of legacyKeys) localStorage.removeItem(key);
      }
    } catch {
      // Хранилище может быть доступно только для чтения.
    }
    const sync = (event: StorageEvent) => {
      if (event.key === preferenceKey || event.key === null) setMode(readMode());
    };
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, []);

  function choose(next: Mode) {
    setMode(next);
    try {
      saveMode(next);
    } catch {
      // Без доступа к хранилищу тема остаётся общей до перезагрузки.
    }
  }

  return (
    <ThemeContext.Provider value={{ mode, dark, choose }}>
      <Outlet />
    </ThemeContext.Provider>
  );
}

export const useDarkTheme = () => useContext(ThemeContext).dark;

export function ThemePicker() {
  const { mode, choose } = useContext(ThemeContext);
  const Icon = modes[mode].icon;
  return (
    <label className="theme-picker" title={['Тема оформления', modes[mode].label].join(' · ')}>
      <Icon aria-hidden="true" />
      <select aria-label="Тема оформления" value={mode} onChange={(e) => choose(e.target.value as Mode)}>
        {Object.entries(modes).map(([id, item]) => (
          <option key={id} value={id}>
            {item.label}
          </option>
        ))}
      </select>
    </label>
  );
}
