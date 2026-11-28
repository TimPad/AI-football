import { expect, test } from '@playwright/test';
import { createTournament, login } from './helpers';

test('two sessions conflict rather than silently overwrite notes', async ({ page, browser }) => {
  await login(page);
  const { path } = await createTournament(page);
  const other = await browser.newContext();
  const second = await other.newPage();
  await login(second);
  await second.goto(path + '?tab=protocol');
  await expect(second.getByText(/Все изменения сохранены/)).toBeVisible();
  let release: () => void = () => {};
  const gate = new Promise<void>((r) => (release = r));
  await second.route('**/api/v1/matches/*/commands', async (route) => {
    await gate;
    await route.continue();
  });
  await second.getByText('Примечания и документы', { exact: true }).click();
  await page.getByText('Примечания и документы', { exact: true }).click();
  await second.getByLabel('Внутренние заметки').fill('Второе окно');
  await second.waitForRequest((r) => r.url().endsWith('/commands'));
  await page.getByLabel('Внутренние заметки').fill('Первое окно');
  await expect(page.getByText(/Сохранено · Внутренние/)).toBeVisible();
  release();
  await expect(second.getByRole('heading', { name: 'Конфликт изменений' })).toBeVisible();
  await expect(second.getByLabel('Внутренние заметки')).toHaveValue('Второе окно');
  await expect(second.getByText('Применить как новое изменение')).toBeVisible();
  await other.close();
});
