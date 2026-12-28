import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { expect, it } from 'vitest';
import { PublicShell } from './PublicShell';

it('offers one sign-in entry that leads to either cabinet', () => {
  render(
    <MemoryRouter>
      <Routes>
        <Route element={<PublicShell />}>
          <Route path="/" element={<p>Главная</p>} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
  expect(screen.queryByRole('link', { name: /Кабинет/ })).toBeNull();
  expect(screen.getByRole('link', { name: 'К содержимому' })).toHaveAttribute(
    'href',
    `#${screen.getByRole('main').id}`,
  );
  const button = screen.getByRole('button', { name: 'Войти' });
  expect(button).toHaveAttribute('aria-expanded', 'false');
  fireEvent.click(button);
  expect(button).toHaveAttribute('aria-expanded', 'true');
  expect(screen.getByRole('link', { name: /Капитан команды/ })).toHaveAttribute('href', '/captain');
  expect(screen.getByRole('link', { name: /Организатор/ })).toHaveAttribute('href', '/tournaments');
  fireEvent.keyDown(document, { key: 'Escape' });
  expect(screen.queryByRole('link', { name: /Организатор/ })).toBeNull();
  fireEvent.click(button);
  fireEvent.pointerDown(screen.getByText('Главная'));
  expect(screen.queryByRole('link', { name: /Организатор/ })).toBeNull();
});

it('links AI Football to the home page and keeps navigation independent of filters', () => {
  render(
    <MemoryRouter initialEntries={['/?day=2026-10-20&status=live']}>
      <PublicShell />
    </MemoryRouter>,
  );
  expect(screen.getByRole('link', { name: 'AI Football' })).toHaveAttribute('href', '/');
  expect(screen.getByRole('banner').querySelector('img')).toBeNull();
  expect(screen.getByRole('link', { name: 'Матчи' })).toHaveAttribute('href', '/');
  expect(screen.getByRole('link', { name: 'Турниры' })).toHaveAttribute('href', '/watch/tournaments');
  fireEvent.click(screen.getByRole('button', { name: 'Войти' }));
  expect(screen.getByRole('link', { name: /Организатор/ })).toHaveAttribute('href', '/tournaments');
});
