import { expect, type Page, test } from '@playwright/test';
import { verifiedCaptain } from './captain-helpers';
import { login } from './helpers';

// Контраст текста к фону, считанный из вычисленных стилей (прозрачный фон — берётся у ближайшего непрозрачного предка).
async function contrastOf(page: Page, selector: string) {
  return page.evaluate((sel) => {
    const el = document.querySelector(sel) as HTMLElement;
    if (!el) return 0;
    // color-mix в Chrome возвращает color(srgb ...) с каналами в диапазоне 0–1.
    const rgb = (v: string) => {
      const channels = (v.match(/[\d.]+/g) ?? []).map(Number);
      return v.startsWith('color(srgb ') ? channels.map((c) => c * 255) : channels;
    };
    const lum = ([r, g, b]: number[]) => {
      const f = (c: number) => {
        c /= 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      };
      return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
    };
    let bg = el;
    while (
      bg &&
      (getComputedStyle(bg).backgroundColor === 'rgba(0, 0, 0, 0)' ||
        getComputedStyle(bg).backgroundColor === 'transparent')
    )
      bg = bg.parentElement as HTMLElement;
    const a = lum(rgb(getComputedStyle(el).color)),
      b = lum(rgb(getComputedStyle(bg ?? document.body).backgroundColor));
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  }, selector);
}
const darkBody = (page: Page) =>
  page.evaluate(() => {
    const [r, g, b] = (getComputedStyle(document.documentElement).backgroundColor.match(/\d+/g) ?? []).map(Number);
    return (r + g + b) / 3 < 40;
  });

test('Сайт зрителя учитывает системную тему и сохраняет контраст на телефоне и компьютере', async ({
  page,
  browser,
}) => {
  await login(page);
  const session = await (await page.request.get('/api/v1/auth/me')).json();
  const headers = { 'X-CSRF-Token': session.csrf_token, Origin: new URL(page.url()).origin };
  const call = async (path: string, data?: unknown, method = 'POST') => {
    const r = await page.request.fetch(`/api/v1${path}`, { method, data, headers });
    expect(r.ok(), await r.text()).toBeTruthy();
    return r.json();
  };
  const suffix = crypto.randomUUID().slice(0, 6);
  const t = await call('/tournaments', {
    name: `Тёмный кубок ${suffix}`,
    season: '2026',
    starts_on: '2026-11-01',
    ends_on: '2026-12-31',
    timezone: 'Europe/Moscow',
    visibility: 'public',
  });
  const preset = (await call('/tournaments/regulation-presets', undefined, 'GET')).items[0].rules;
  const reg = await call(`/tournaments/${t.id}/regulations`, { variant_name: 'Основной', rules: preset });
  const entries: string[] = [];
  for (let i = 1; i <= 4; i++) {
    const team = await call('/teams', { name: `Ночь ${i} ${suffix}` });
    entries.push((await call(`/tournaments/${t.id}/entries`, { team_id: team.id })).id);
  }
  const stages = (
    await call(`/tournaments/${t.id}/format`, {
      template: 'playoff',
      regulation_id: reg.id,
      request_id: crypto.randomUUID(),
    })
  ).stages;
  await call(`/stages/${stages[0].id}/draw`, {
    method: 'seeded',
    seed: 0,
    seeding: entries,
    expected_revision: 0,
    request_id: crypto.randomUUID(),
  });
  for (const width of [375, 1440]) {
    const guest = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: 'dark' });
    const p = await guest.newPage();
    await p.goto(`/watch/tournaments/${t.id}`);
    await expect(p.locator('.pair-card').first()).toBeVisible();
    expect(await darkBody(p)).toBe(true);
    expect(
      await contrastOf(p, '.pair-card .pair-team span:not(.team-logo), .pair-card .pair-team .team-path'),
    ).toBeGreaterThanOrEqual(4.5);
    expect(await contrastOf(p, '.pair-leg')).toBeGreaterThanOrEqual(4.5);
    expect(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await p.screenshot({ path: `test-results/public-dark-${width}.png`, fullPage: true });
    await p.goto('/');
    expect(await darkBody(p)).toBe(true);
    expect(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await guest.close();
  }
});

const picker = (page: Page) => page.getByRole('combobox', { name: 'Тема оформления', exact: true });

test('Общая тема сохраняется после перезагрузки и синхронизируется между вкладками', async ({ page, context }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('/?day=2026-10-20&status=finished');
  const url = page.url();
  await expect(picker(page)).toHaveValue('system');
  await picker(page).selectOption('dark');
  expect(await darkBody(page)).toBe(true);
  await expect(page).toHaveURL(url);
  await page.reload();
  await expect(picker(page)).toHaveValue('dark');
  expect(await darkBody(page)).toBe(true);
  const captain = await context.newPage();
  await captain.emulateMedia({ colorScheme: 'light' });
  await captain.goto('/captain/login');
  await expect(picker(captain)).toHaveValue('dark');
  for (const width of [761, 390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    const loginButton = page.getByRole('button', { name: 'Войти', exact: true });
    await expect(loginButton).toBeInViewport({ ratio: 1 });
    await expect(picker(page)).toBeInViewport({ ratio: 1 });
  }
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(page.getByRole('link', { name: /Капитан команды/ })).toBeInViewport({ ratio: 1 });
  await page.keyboard.press('Escape');
  await page.emulateMedia({ colorScheme: 'dark' });
  await picker(captain).selectOption('light');
  await expect(picker(page)).toHaveValue('light');
  expect(await darkBody(page)).toBe(false);
  await picker(page).selectOption('system');
  await expect(picker(captain)).toHaveValue('system');
  expect(await darkBody(page)).toBe(true);
  expect(await darkBody(captain)).toBe(false);
  await captain.close();
});

test('Переходы между сайтом зрителя и кабинетами сохраняют тему', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('/login');
  await expect(picker(page)).toHaveValue('system');
  expect(await darkBody(page)).toBe(true);
  await page.getByLabel('Логин', { exact: true }).fill('проверка');
  await picker(page).selectOption('light');
  await expect(page.getByLabel('Логин', { exact: true })).toHaveValue('проверка');
  expect(await darkBody(page)).toBe(false);
  await page.goto('/captain/register');
  await expect(picker(page)).toHaveValue('light');
  expect(await darkBody(page)).toBe(false);
  await page.emulateMedia({ colorScheme: 'light' });
  await picker(page).selectOption('dark');
  await login(page);
  await expect(picker(page)).toHaveValue('dark');
  expect(await darkBody(page)).toBe(true);
  await expect(page.getByRole('link', { name: 'AI Football' })).toHaveAttribute('href', '/tournaments');
  const archive = page.getByRole('button', { name: 'Архив', exact: true });
  await archive.click();
  await expect(archive).toHaveAttribute('aria-pressed', 'true');
  await expect(archive.locator('[data-glass-highlight]')).toBeVisible();
  expect(await contrastOf(page, '.tournament-filter [data-glass-highlight]')).toBeGreaterThanOrEqual(4.5);
  await page.getByRole('link', { name: 'Открыть сайт' }).click();
  await expect(page.getByRole('navigation', { name: 'Навигация зрителя' })).toBeVisible();
  await expect(picker(page)).toHaveValue('dark');
  expect(await darkBody(page)).toBe(true);
  await picker(page).selectOption('light');
  await page.goBack();
  await expect(archive).toBeVisible();
  await expect(picker(page)).toHaveValue('light');
  expect(await darkBody(page)).toBe(false);
  await picker(page).selectOption('system');
  expect(await darkBody(page)).toBe(false);
  await page.emulateMedia({ colorScheme: 'dark' });
  await expect.poll(() => darkBody(page)).toBe(true);
});

test('В кабинете капитана тёмная тема сохраняет навигацию и выделение на узком экране', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.emulateMedia({ colorScheme: 'dark' });
  await verifiedCaptain(page, `theme-${crypto.randomUUID()}@example.test`);
  expect(await darkBody(page)).toBe(true);
  const nav = page.getByRole('navigation', { name: 'Кабинет капитана' });
  const check = nav.getByRole('link', { name: 'Проверка игроков' });
  await check.click();
  await expect(check).toHaveAttribute('aria-current', 'page');
  await expect(check.locator('[data-glass-highlight]')).toBeVisible();
  expect(await contrastOf(page, '.captain-shell .glass-switch [data-glass-highlight]')).toBeGreaterThanOrEqual(4.5);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await picker(page).selectOption('light');
  await expect(check).toHaveAttribute('aria-current', 'page');
  expect(await darkBody(page)).toBe(false);
  await page.reload();
  await expect(picker(page)).toHaveValue('light');
  await nav.getByRole('link', { name: 'Мои команды' }).click();
  await expect(page.getByRole('heading', { name: 'Мои команды' })).toBeVisible();
  await page.getByRole('link', { name: 'AI Football' }).click();
  await expect(picker(page)).toHaveValue('light');
  expect(await darkBody(page)).toBe(false);
  await picker(page).selectOption('dark');
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await page.getByRole('link', { name: /Капитан команды/ }).click();
  await expect(nav).toBeVisible();
  await expect(picker(page)).toHaveValue('dark');
  expect(await darkBody(page)).toBe(true);
});
