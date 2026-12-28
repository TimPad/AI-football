import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { TournamentRail } from '../features/navigation/rail';
import { SectionNavigation } from './match/SectionNavigation';

afterEach(() => vi.unstubAllGlobals());

it('keeps only the active step current while highlighting its parent in the organizer menu', async () => {
  const onSelect = vi.fn();
  const user = userEvent.setup();
  render(
    <SectionNavigation
      items={[
        { id: 'overview', label: 'Обзор' },
        {
          id: 'info',
          label: 'Протокол',
          steps: [
            { id: 'info', label: 'Сведения' },
            { id: 'lineup', label: 'Состав' },
          ],
        },
      ]}
      selected="info"
      onSelect={onSelect}
    />,
  );
  const nav = screen.getByRole('navigation');
  expect(within(nav).getByRole('link', { name: 'Протокол' }).querySelector('[data-glass-highlight]')).not.toBeNull();
  expect(within(nav).getByRole('link', { current: 'page' })).toHaveTextContent('Сведения');
  await user.click(within(nav).getByRole('link', { name: 'Состав' }));
  expect(onSelect).toHaveBeenCalledWith('lineup');
});

it.each(['forced-colors: active', 'prefers-reduced-transparency: reduce'])(
  'respects %s and keeps standard rail links',
  (feature) => {
    vi.stubGlobal('WebGL2RenderingContext', class {});
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: query.includes(feature),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    render(
      <MemoryRouter>
        <TournamentRail id="t1" name="Кубок" active="info" analytics={false} />
      </MemoryRouter>,
    );
    const current = screen.getByRole('link', { current: 'page' });
    expect(current).toHaveTextContent('Настройки');
    expect(current).toHaveAttribute('href', '/tournaments/t1?tab=rules');
    expect(current.closest('[data-glass-host]')).toBeNull();
    expect(current.querySelector('[data-glass-highlight]')).not.toBeNull();
  },
);
