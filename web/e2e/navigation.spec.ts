import { expect, test } from '@playwright/test';
import { login } from './helpers';

test('compact navigation keeps the page reachable and restores focus after dismissal', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 680 });
  await page.goto('/');
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', { name: 'К содержимому' });
  await expect(skip).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#main-content')).toBeFocused();
  const loginMenu = page.getByRole('button', { name: 'Войти' });
  await loginMenu.click();
  await page.keyboard.press('Escape');
  await expect(loginMenu).toBeFocused();
  await login(page);
  const drawer = page.locator('#cabinet-drawer');
  const toggle = page.getByRole('button', { name: 'Меню' });
  await expect(drawer).toBeHidden();
  await toggle.click();
  await expect(drawer.getByRole('link', { name: 'Все турниры' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(toggle).toBeFocused();
  await toggle.click();
  await drawer.getByRole('link', { name: 'Игроки' }).click();
  await expect(drawer).toBeHidden();
  await expect(page.getByRole('searchbox', { name: 'Найти игрока' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});

test('the step strip reveals a deep link on a phone without scrolling the page', async ({ page }) => {
  await login(page);
  const { csrf_token } = await (await page.request.get('/api/v1/auth/me')).json();
  const created = await page.request.post('/api/v1/tournaments', {
    headers: { 'X-CSRF-Token': csrf_token, Origin: new URL(page.url()).origin },
    data: {
      name: `Проверка шагов ${crypto.randomUUID().slice(0, 6)}`,
      season: '2026',
      starts_on: '2026-10-01',
      ends_on: '2026-12-31',
      visibility: 'draft',
    },
  });
  expect(created.ok()).toBeTruthy();
  const { id } = await created.json();
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto(`/tournaments/${id}/setup?step=review`);
  await expect(page.locator('.setup-steps [aria-current]')).toBeInViewport({ ratio: 1, timeout: 2500 });
  expect(await page.evaluate(() => window.scrollY)).toBe(0);
  await page.goto(`/tournaments/${id}?tab=matches`);
  await page.getByRole('button', { name: 'Меню' }).click();
  const drawer = page.locator('#cabinet-drawer');
  await drawer.locator('a[href$="tab=teams"]').click();
  await expect(drawer).toBeHidden();
  await expect(page.locator('#main-content')).not.toHaveAttribute('inert', '');
});

test('live score details leave enough room for team names on a narrow phone', async ({ page }) => {
  const tournament = { id: 'demo', name: 'Кубок', season: '2026' };
  await page.route('**/api/v1/public/matches?*', (route) =>
    route.fulfill({
      json: {
        day: '2026-12-04',
        total: 1,
        next_cursor: null,
        tournament_totals: { demo: 1 },
        items: [
          {
            id: 'demo-match',
            tournament,
            status: 'live',
            scheduled_at: '2026-12-04T15:00:00Z',
            home_name: 'Ротор',
            away_name: 'Локомотив',
            score: { home: 2, away: 2 },
          },
        ],
      },
    }),
  );
  await page.setViewportSize({ width: 320, height: 680 });
  await page.goto('/?day=2026-12-04');
  const row = page.locator('.center-group .center-match');
  await expect(row).toContainText('Опубликованный счёт');
  const team = row.getByText('Локомотив', { exact: true });
  expect(await team.evaluate((el) => el.clientHeight < Number.parseFloat(getComputedStyle(el).fontSize) * 2)).toBe(
    true,
  );
});
