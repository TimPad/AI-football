import { spawnSync } from 'node:child_process';
import { expect, test } from '@playwright/test';
import { assignTrack, task } from './helpers';

test('private episode review, safe retry, confirmation and a new review version', async ({ page, browser }) => {
  const seed = spawnSync('../.venv/bin/python', ['../scripts/seed_understanding_e2e.py'], { encoding: 'utf8' });
  if (seed.status !== 0) throw Error(seed.stderr);
  const data = JSON.parse(seed.stdout);
  async function login(login: string) {
    await page.goto('/login');
    await page.getByLabel('Логин', { exact: true }).fill(login);
    await page.getByLabel('Пароль', { exact: true }).fill('e2e-only-password');
    await page.getByRole('button', { name: 'Войти', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Турниры', exact: true })).toBeVisible();
  }
  await login('e2e-analyst');
  await page.goto(`/matches/${data.match_id}`);
  await task(page, 'Проверка').click();
  await page.getByText('Эпизоды и проверка командами', { exact: true }).click();
  await page.getByRole('button', { name: 'Эпизоды', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Эпизоды матча', exact: true })).toBeVisible();
  await expect(page.getByText('Полнота записи не установлена', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Кадры эпизода e1' }).click();
  const image = page.getByAltText(/Кадр.*00:01/);
  await expect(image).toBeVisible();
  await expect.poll(() => image.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBeGreaterThan(0);
  await page.getByRole('button', { name: 'К проверке игроков', exact: true }).click();
  await assignTrack(page, 1, data.home_player_id);
  await assignTrack(page, 2, data.home_player_id);
  await assignTrack(page, 3, data.away_player_id);
  await page.getByRole('button', { name: 'Сохранить сопоставление' }).click();
  await expect(page.getByText(/Предположение: №7/)).toBeVisible();
  // Сопоставление поднимает ревизию; черновик эпизода, начатый до перезапроса, справедливо станет «Версия изменилась».
  await page.waitForLoadState('networkidle');
  const requests: string[] = [];
  let lose = true;
  await page.route('**/understanding/reviews', async (route) => {
    requests.push(route.request().postData()!);
    if (lose) {
      lose = false;
      await route.fetch();
      await route.abort('failed');
    } else await route.continue();
  });
  await page.getByRole('button', { name: 'Эпизоды', exact: true }).click();
  await page.getByRole('button', { name: 'Исправить эпизод e1' }).click();
  await page.getByLabel('Тип эпизода').selectOption('shot_candidate');
  await page.getByLabel('Причина решения').fill('Удар мимо — демонстрация');
  await page.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Повторить решение', exact: true })).toBeVisible();
  await page.reload();
  await task(page, 'Проверка').click();
  await expect(page.getByLabel('Причина решения')).toHaveValue('Удар мимо — демонстрация');
  await page.getByRole('button', { name: 'Повторить решение', exact: true }).click();
  await expect(page.getByText('Исправлен', { exact: true })).toBeVisible();
  expect(requests[0]).toBe(requests[1]);
  await page.getByRole('button', { name: 'Принять эпизод e1' }).click();
  await page.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
  await expect(page.getByText('Принят', { exact: true })).toBeVisible();
  await expect(page.locator('#episode-e1').getByRole('heading')).toContainText('Возможный удар');
  await page.getByRole('button', { name: 'Отклонить эпизод e1' }).click();
  await page.getByLabel('Причина решения').fill('Недостаточно кадров');
  await page.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
  await expect(page.getByText('Отклонён', { exact: true })).toBeVisible();
  await expect(page.getByText('Пока нет принятых эпизодов.')).toBeVisible();
  await page.getByRole('button', { name: 'Принять эпизод e1' }).click();
  await page.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
  await expect(page.getByText('Принят', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Сохранить разметку игроков', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Результат обработки', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Исправить эпизод e1' })).toHaveCount(0);
  await page.getByText('Исправить данные', { exact: true }).click();
  await page.getByRole('button', { name: 'Исправить игроков' }).click();
  await expect(page.getByRole('heading', { name: 'Проверьте игроков', exact: true })).toBeVisible();
  await page.getByText('Эпизоды и проверка командами', { exact: true }).click();
  await page.getByRole('button', { name: 'Эпизоды', exact: true }).click();
  await expect(page.getByText('Принят', { exact: true })).toBeVisible();
  const guest = await browser.newContext();
  const r = await guest.request.get(
    `/api/v1/matches/${data.match_id}/analysis/runs/${data.run_id}/understanding/evidence/f1`,
  );
  expect(r.status()).toBe(401);
  await guest.close();
  // Inspect the actual rendered layout at desktop and mobile sizes.
  await page.screenshot({ path: 'test-results/understanding-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Кадры эпизода e1' }).click();
  await expect(page.getByAltText(/Кадр.*00:01/).first()).toBeVisible();
  await page.screenshot({ path: 'test-results/understanding-mobile.png', fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole('button', { name: 'Выйти', exact: true }).click();
  await login('e2e-admin');
  const denied = await page.request.get(`/api/v1/matches/${data.match_id}/analysis/runs/${data.run_id}/understanding`);
  expect(denied.status()).toBe(403);
});
