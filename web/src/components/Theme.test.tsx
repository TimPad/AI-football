import { fireEvent, render, screen } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { ThemeLayout, ThemePicker } from './Theme';

function renderTheme() {
  render(
    <MemoryRouter>
      <Routes>
        <Route element={<ThemeLayout />}>
          <Route
            path="/"
            element={
              <>
                <ThemePicker />
                <Link to="/login">Войти</Link>
              </>
            }
          />
          <Route path="/login" element={<ThemePicker />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
}

const picker = () => screen.getByRole('combobox', { name: 'Тема оформления' });
afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

it.each([
  [null, 'dark', null, 'dark'],
  ['light', 'dark', null, 'light'],
  ['light', null, 'dark', 'dark'],
  ['invalid', null, null, 'system'],
])('переносит тему зрителя %s и кабинетов %s с учётом общей настройки %s', (viewer, cabinet, shared, expected) => {
  if (viewer) localStorage.setItem('ai-football.viewer.theme', viewer);
  if (cabinet) localStorage.setItem('ai-football.cabinet.theme', cabinet);
  if (shared) localStorage.setItem('ai-football.theme', shared);
  renderTheme();
  expect(picker()).toHaveValue(expected);
  expect(localStorage.getItem('ai-football.theme')).toBe(expected === 'system' ? null : expected);
  expect(localStorage.getItem('ai-football.viewer.theme')).toBeNull();
  expect(localStorage.getItem('ai-football.cabinet.theme')).toBeNull();
  fireEvent.change(picker(), { target: { value: 'system' } });
  expect(localStorage.getItem('ai-football.theme')).toBeNull();
});

it('сохраняет выбор при переходе даже с заблокированным хранилищем', () => {
  vi.spyOn(window, 'localStorage', 'get').mockImplementation(() => {
    throw new DOMException('Storage blocked', 'SecurityError');
  });
  renderTheme();
  fireEvent.change(picker(), { target: { value: 'dark' } });
  fireEvent.click(screen.getByRole('link', { name: 'Войти' }));
  expect(picker()).toHaveValue('dark');
  expect(document.documentElement.dataset.theme).toBe('dark');
});
