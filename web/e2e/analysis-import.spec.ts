import { spawnSync } from 'node:child_process';
import { expect, test } from '@playwright/test';
import { assignTrack, openTrackBrowser, task } from './helpers';

function packageFor(job: unknown, mode: 'valid' | 'foreign' | 'events' = 'valid') {
  // events — пакет версии 3 с передачами по мячу (две передачи команды A)
  const code =
    "import sys,json; from test_analysis_exchange import result_zip,events_doc; job=json.load(sys.stdin)\ndef mutate(m,r,t,c):\n for p in r['periods'][0]['players']: p['heatmap_s'][0][0]=1\n if sys.argv[1]=='foreign': m.update(match_id='00000000-0000-0000-0000-000000000001')\n if sys.argv[1]=='events': m.update(contract_version='3')\nextras={'events.json':events_doc()} if sys.argv[1]=='events' else None\nsys.stdout.buffer.write(result_zip(job,mutate=mutate,extras=extras))";
  const result = spawnSync('../.venv/bin/python', ['-c', code, mode], {
    input: JSON.stringify(job),
    env: { ...process.env, PYTHONPATH: '../tests' },
  });
  if (result.status !== 0) throw Error(result.stderr.toString());
  return result.stdout;
}
// Когда результат уже загружен, загрузка нового свёрнута в «Новая обработка записи».
async function openUpload(page: import('@playwright/test').Page) {
  const box = page.locator('details.analysis-upload');
  if ((await box.getAttribute('open')) === null) await box.locator(':scope > summary').click();
}
test('external report → identities → one-match history → separate publication and safe retries', async ({
  page,
  browser,
}) => {
  await page.goto('/login');
  await page.getByLabel('Логин', { exact: true }).fill('e2e-analyst');
  await page.getByLabel('Пароль', { exact: true }).fill('e2e-only-password');
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Турниры', exact: true })).toBeVisible();
  const session = await (await page.request.get('/api/v1/auth/me')).json();
  const headers = { 'X-CSRF-Token': session.csrf_token, Origin: new URL(page.url()).origin };
  async function call(path: string, data: unknown, method = 'POST') {
    const r = await page.request.fetch(`/api/v1${path}`, { method, data, headers });
    expect(r.ok(), await r.text()).toBeTruthy();
    return r.json();
  }
  const suffix = crypto.randomUUID().slice(0, 6);
  const hall = await call('/halls', {
    name: `Аналитика ${suffix}`,
    address: 'Тестовый адрес',
    pitch_length_m: 41,
    pitch_width_m: 15.5,
  });
  const camera = await call(`/halls/${hall.id}/camera-profiles`, {
    name: 'Камера',
    expected_hall_revision: hall.revision,
    frame_width: 1000,
    frame_height: 500,
    points: [
      { px: [0, 0], m: [0, 0] },
      { px: [999, 0], m: [41, 0] },
      { px: [999, 499], m: [41, 15.5] },
      { px: [0, 499], m: [0, 15.5] },
    ],
    pitch_polygon_px: [
      [0, 0],
      [999, 0],
      [999, 499],
      [0, 499],
    ],
  });
  const tour = await call('/tournaments', {
    name: `Импорт ${suffix}`,
    visibility: 'public',
    season: '2026',
    starts_on: '2026-10-01',
    ends_on: '2026-12-31',
  });
  const regulation = await call(`/tournaments/${tour.id}/regulations`, { variant_name: 'Группа', rules: {} });
  const entries = [];
  const lineup = [];
  const people = [];
  for (const [side, name] of [
    ['home', 'Север'],
    ['away', 'Юг'],
  ]) {
    const team = await call('/teams', { name: `${name} ${suffix}` });
    const entry = await call(`/tournaments/${tour.id}/entries`, { team_id: team.id });
    entries.push(entry);
    const person = await call('/players', { name: `Игрок ${name} ${suffix}` });
    people.push(person);
    const roster = await call(
      `/entries/${entry.id}/players`,
      { expected_revision: 0, players: [{ player_id: person.id, shirt_number: '7' }] },
      'PUT',
    );
    lineup.push(...roster.players.map((p: { id: string }) => ({ entry_player_id: p.id, side })));
  }
  let match = await call(`/tournaments/${tour.id}/matches`, {
    home_entry_id: entries[0].id,
    away_entry_id: entries[1].id,
    regulation_id: regulation.id,
    scheduled_at: '2026-10-20T18:00:00+03:00',
    hall_id: hall.id,
    camera_profile_id: camera.id,
  });
  match = await call(`/matches/${match.id}/commands`, {
    request_id: crypto.randomUUID(),
    expected_revision: match.revision,
    kind: 'set_lineup',
    payload: { players: lineup },
  });
  const path = `/matches/${match.id}`;
  await page.goto(path);
  await task(page, 'Проверка').click();
  await openUpload(page);
  await page.getByRole('button', { name: 'Создать задание', exact: true }).click();
  await page.getByText('Задания и версии отчёта', { exact: true }).click();
  await expect(page.getByRole('link', { name: 'Скачать job.zip' })).toBeVisible();
  const overview = await (await page.request.get(`/api/v1${path}/analysis`)).json();
  const job = overview.jobs[0];
  const raw = packageFor(job, 'events');
  const ids: string[] = [];
  let lose = true;
  await page.route(`**/api/v1${path}/analysis/imports`, async (route) => {
    ids.push(route.request().headers()['x-request-id']);
    if (lose) {
      lose = false;
      await route.fetch();
      await route.abort('failed');
    } else await route.continue();
  });
  await page
    .getByLabel('Пакет результата ZIP')
    .setInputFiles({ name: 'result.zip', mimeType: 'application/zip', buffer: raw });
  await page.getByRole('button', { name: 'Загрузить результат', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Повторить отправку', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Повторить отправку', exact: true }).click();
  await openTrackBrowser(page);
  await expect(page.getByLabel('Игрок фрагмента 1')).toBeVisible();
  expect(ids[0]).toBe(ids[1]);
  for (const id of [1, 2]) await assignTrack(page, id, people[0].id);
  await assignTrack(page, 3, people[1].id);
  await page.getByRole('button', { name: 'Сохранить сопоставление', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Сохранить разметку игроков' })).toBeEnabled();
  await page.getByRole('button', { name: 'Сохранить разметку игроков' }).click();
  await expect(page.getByRole('heading', { name: 'Результат обработки' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Передачи: карта и точность' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Рейтинг матча' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Перемещения игроков' })).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.setViewportSize({ width: 1440, height: 1000 });
  // Подтверждённое сопоставление сразу даёт оценкам время на площадке и передачи из видео
  await expect(page.locator('.auto-sources')).toContainText(
    /Для оценок создано автоматически: участие №\d+ — время на площадке у \d+ игрок/,
  );
  await expect(page.locator('.auto-sources')).toContainText('2 передачи');
  await expect(
    page.getByRole('table', { name: 'Показатели игроков' }).getByRole('cell', { name: '210', exact: true }),
  ).toBeVisible();
  const guest = await browser.newContext();
  const spectator = await guest.newPage();
  let r = await spectator.request.get(`/api/v1/public${path}/analysis`);
  expect(r.status()).toBe(404);
  await page.getByRole('button', { name: 'Опубликовать статистику' }).click();
  await expect(page.getByText('Аналитика на сайте', { exact: true })).toBeVisible();
  await expect(page.locator('.auto-sources .warning')).toContainText('Протокол матча не опубликован');
  r = await spectator.request.get(`/api/v1/public${path}/analysis`);
  expect(r.ok()).toBeTruthy();
  const published = await r.json();
  expect(JSON.stringify(published)).not.toContain('track_id');
  expect(JSON.stringify(published)).not.toContain('context_hash');
  await spectator.goto(`/watch${path}?tab=stats&group=movement`);
  await expect(spectator.getByRole('heading', { name: 'Статистика', exact: true })).toBeVisible();
  // Передачи по мячу публикуются вместе с видеоанализом и помечены «авто»
  const passes = spectator.locator('.stat-row', { hasText: 'Точные передачи' }).first();
  await expect(passes).toContainText('50 %');
  await expect(passes).toContainText('1/2');
  await expect(passes.getByText('авто', { exact: true })).toBeVisible();
  await expect(spectator.getByRole('heading', { name: 'Карта ударов' })).toHaveCount(0);
  await spectator
    .getByRole('table', { name: 'Показатели игроков' })
    .getByRole('button', { name: people[0].name, exact: true })
    .click();
  const mapSize = await spectator
    .getByRole('dialog', { name: people[0].name })
    .getByRole('img', { name: /время наблюдения по ячейкам/ })
    .boundingBox();
  expect(mapSize!.height).toBeGreaterThan(100);
  await page.getByText('Показатели этой версии').click();
  await page.getByRole('link', { name: `7 · ${people[0].name}`, exact: true }).click();
  await expect(page.getByText(/1 матчей с активным отчётом/)).toBeVisible();
  await expect(page.getByRole('cell', { name: '210', exact: true })).toBeVisible();
  await page.goto(path);
  await task(page, 'Проверка').click();
  // A second import does not change publication; confirming it replaces history.
  const second = packageFor(job);
  await openUpload(page);
  await page
    .getByLabel('Пакет результата ZIP')
    .setInputFiles({ name: 'second.zip', mimeType: 'application/zip', buffer: second });
  await page.getByRole('button', { name: 'Загрузить результат' }).click();
  await expect(page.getByRole('heading', { name: 'Проверьте игроков', exact: true })).toBeVisible();
  for (const id of [1, 2]) await assignTrack(page, id, people[0].id);
  await assignTrack(page, 3, people[1].id);
  await page.getByRole('button', { name: 'Сохранить сопоставление' }).click();
  await expect(page.getByRole('button', { name: 'Сохранить разметку игроков' })).toBeEnabled();
  await page.getByRole('button', { name: 'Сохранить разметку игроков' }).click();
  await expect(page.getByRole('heading', { name: 'Результат обработки' })).toBeVisible();
  const history = await (await page.request.get(`/api/v1/players/${people[0].id}/analysis`)).json();
  expect(history.match_count).toBe(1);
  expect(history.totals.distance_m).toBe(210);
  expect((await (await spectator.request.get(`/api/v1/public${path}/analysis`)).json()).run_id).toBe(published.run_id);
  await page.getByText('Исправить данные', { exact: true }).click();
  await page.getByRole('button', { name: 'Исправить игроков' }).click();
  await openTrackBrowser(page);
  await expect(page.getByLabel('Игрок фрагмента 1')).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Разрезать трек', exact: true }).click();
  await page.getByText('Видео целиком и ввод времени').click();
  // Введённое время становится разрезом по «Добавить разрез» (или Enter); разрезов может быть несколько.
  await page.getByLabel('Момент разреза').fill('0:20');
  await page.getByRole('button', { name: 'Добавить разрез' }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole('button', { name: 'Сохранить разрез' }).click();
  await page.getByRole('button', { name: 'Трек после разреза · 5' }).click();
  await expect(page.getByLabel('Игрок фрагмента 5')).toHaveValue('');
  await expect(
    page.getByRole('article', { name: 'Материал трека' }).getByText('0:20–1:00', { exact: true }),
  ).toBeVisible();
  await page.reload();
  await expect(page.getByLabel('Игрок фрагмента 5')).toHaveValue('');
  await page.getByLabel('Игрок фрагмента 5').selectOption(people[0].id);
  await page.getByRole('button', { name: 'Разрезать трек', exact: true }).click();
  await page.getByText('Видео целиком и ввод времени').click();
  await page.getByLabel('Момент разреза').fill('0:40');
  await page.getByLabel('Момент разреза').press('Enter');
  await page.getByLabel('Игрок части 1').selectOption(people[0].id);
  await page.getByLabel('Игрок части 2').selectOption(people[0].id);
  await page.route(
    '**/track-split',
    async (route) => {
      expect((await route.fetch()).ok()).toBeTruthy();
      await route.abort('failed');
    },
    { times: 1 },
  );
  await page.getByRole('button', { name: 'Сохранить разрез' }).click();
  await page.getByRole('button', { name: 'Повторить отправку', exact: true }).click();
  await expect(page.getByRole('button', { name: 'По фрагментам · 5' })).toBeVisible();
  await expect(page.getByRole('status', { name: 'Сохранение' })).toHaveText('сохранено');
  await expect(page.getByRole('region', { name: 'Разрезание трека' })).toHaveCount(0);
  await expect(page.getByRole('alert', { name: 'Черновик устарел' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Трек после разреза · 7' }).click();
  await expect(page.getByLabel('Игрок фрагмента 7')).toHaveValue(people[0].id);
  expect((await (await spectator.request.get(`/api/v1/public${path}/analysis`)).json()).run_id).toBe(published.run_id);
  // Раскраска кадров: конец трека 2 (2:00–4:00) — другой игрок соперника. Кадры подменены, команда сервера настоящая.
  await page.route('**/track-paint-frames/**', (route) =>
    route.fulfill({
      json: {
        step_s: 30,
        frames: [120, 150, 180, 210, 240].map((at_s) => ({
          at_s,
          image: 'data:image/gif;base64,R0lGODlhAQABAAAAACw=',
        })),
      },
    }),
  );
  await page.getByLabel('Фильтр треков').selectOption('all');
  await page.getByRole('button', { name: /^Очередь · / }).click();
  await page
    .getByRole('navigation', { name: 'Очередь треков' })
    .getByRole('button', { name: /Трек 2(?!\d)/ })
    .click();
  await page.getByRole('button', { name: 'Раскрасить по кадрам' }).click();
  await page.getByRole('button', { name: /^Другой игрок/ }).click();
  await page.getByRole('button', { name: /^Кадр 3:30,0/ }).click();
  await page.getByRole('button', { name: /^Кадр 4:00,0/ }).click({ modifiers: ['Shift'] });
  await expect(page.getByLabel('Итог раскраски')).toContainText('Трек 2: 2:00,0–3:15,0');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page
    .getByRole('region', { name: 'Раскраска кадров' })
    .getByRole('button', { name: /^Сохранить/ })
    .click();
  await expect(page.getByRole('region', { name: 'Раскраска кадров' })).toHaveCount(0);
  const versions = await (await page.request.get(`/api/v1${path}/analysis`)).json();
  const reviewId = versions.runs.find((r: { status: string }) => r.status === 'review').id;
  const painted = await (await page.request.get(`/api/v1${path}/analysis/runs/${reviewId}`)).json();
  const parts = painted.tracks
    .filter((t: { split_from?: number }) => t.split_from === 2)
    .sort((a: { intervals: number[][] }, b: { intervals: number[][] }) => a.intervals[0][0] - b.intervals[0][0]);
  expect(parts.map((t: { team: string; intervals: number[][] }) => [t.team, t.intervals])).toEqual([
    ['A', [[120, 195]]],
    ['B', [[195, 240]]],
  ]);
  const byTrack = new Map(painted.assignments.map((a: { track_id: number }) => [a.track_id, a]));
  expect((byTrack.get(parts[0].track_id) as { player_id: string }).player_id).toBe(people[0].id);
  expect(byTrack.has(parts[1].track_id)).toBe(false);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await openUpload(page);
  await page
    .getByLabel('Пакет результата ZIP')
    .setInputFiles({ name: 'foreign.zip', mimeType: 'application/zip', buffer: packageFor(job, 'foreign') });
  await page.getByRole('button', { name: 'Загрузить результат' }).click();
  await expect(page.getByRole('alert')).toBeVisible();
  expect((await (await spectator.request.get(`/api/v1/public${path}/analysis`)).json()).run_id).toBe(published.run_id);
  await spectator.goto('/login');
  await spectator.getByLabel('Логин', { exact: true }).fill('e2e-admin');
  await spectator.getByLabel('Пароль', { exact: true }).fill('e2e-only-password');
  await spectator.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(spectator.getByRole('heading', { name: 'Турниры', exact: true })).toBeVisible();
  await spectator.goto(path);
  await task(spectator, 'Проверка').click();
  await expect(spectator.getByRole('button', { name: 'Создать задание' })).toHaveCount(0);
  await guest.close();
});
