import { spawnSync } from 'node:child_process';
import { expect, test } from '@playwright/test';
import { verifiedCaptain } from './captain-helpers';
import { task as matchTask } from './helpers';

test('two captains confirm their own players, then Admin+ technically confirms and separately publishes', async ({
  page,
  browser,
}) => {
  await page.goto('/login');
  await page.getByLabel('Логин', { exact: true }).fill('e2e-analyst');
  await page.getByLabel('Пароль', { exact: true }).fill('e2e-only-password');
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Турниры', exact: true })).toBeVisible();
  const suffix = crypto.randomUUID().slice(0, 8);
  const admin = await (await page.request.get('/api/v1/auth/me')).json();
  const headers = { Origin: new URL(page.url()).origin, 'X-CSRF-Token': admin.csrf_token };
  async function call(path: string, data?: unknown, method = 'POST') {
    const r = await page.request.fetch('/api/v1' + path, { method, headers, data });
    expect(r.ok(), await r.text()).toBe(true);
    return r.json();
  }
  const hall = await call('/halls', {
    name: `Капитан CV ${suffix}`,
    address: 'Синтетическая, 1',
    pitch_length_m: 40,
    pitch_width_m: 20,
  });
  const camera = await call(`/halls/${hall.id}/camera-profiles`, {
    name: 'Камера',
    expected_hall_revision: hall.revision,
    frame_width: 1000,
    frame_height: 500,
    points: [
      { px: [0, 0], m: [0, 0] },
      { px: [999, 0], m: [40, 0] },
      { px: [999, 499], m: [40, 20] },
      { px: [0, 499], m: [0, 20] },
    ],
    pitch_polygon_px: [
      [0, 0],
      [999, 0],
      [999, 499],
      [0, 499],
    ],
  });
  const tournament = await call('/tournaments', {
    name: `Кубок капитанов ${suffix}`,
    season: '2026',
    starts_on: '2026-10-01',
    ends_on: '2027-05-30',
    visibility: 'public',
  });
  const regulation = await call(`/tournaments/${tournament.id}/regulations`, { variant_name: 'Основной', rules: {} });
  const contexts = await Promise.all([browser.newContext(), browser.newContext()]);
  const caps = await Promise.all(contexts.map((c) => c.newPage()));
  const sessions = [];
  for (let i = 0; i < 2; i++) sessions.push(await verifiedCaptain(caps[i], `identity-${i}-${suffix}@example.test`));
  const teams = [];
  const grants = [];
  const people = [];
  const entries = [];
  const lineup = [];
  for (let i = 0; i < 2; i++) {
    const side = i ? 'away' : 'home';
    const team = await call('/teams', { name: `${i ? 'Юг' : 'Север'} ${suffix}` });
    teams.push(team);
    const entry = await call(`/tournaments/${tournament.id}/entries`, { team_id: team.id });
    entries.push(entry);
    const player = await call('/players', { name: `Игрок ${i} ${suffix}` });
    people.push(player);
    const roster = await call(
      `/entries/${entry.id}/players`,
      { expected_revision: 0, players: [{ player_id: player.id, shirt_number: '7' }] },
      'PUT',
    );
    lineup.push(...roster.players.map((p: { id: string }) => ({ entry_player_id: p.id, side })));
    grants.push(
      await call(`/teams/${team.id}/captain-grants`, {
        request_id: crypto.randomUUID(),
        account_id: sessions[i].id,
        reason: 'Синтетическая проверка',
      }),
    );
  }
  let match = await call(`/tournaments/${tournament.id}/matches`, {
    home_entry_id: entries[0].id,
    away_entry_id: entries[1].id,
    regulation_id: regulation.id,
    hall_id: hall.id,
    camera_profile_id: camera.id,
    scheduled_at: '2026-10-20T18:00:00+03:00',
  });
  match = await call(`/matches/${match.id}/commands`, {
    request_id: crypto.randomUUID(),
    expected_revision: match.revision,
    kind: 'set_lineup',
    payload: { players: lineup },
  });
  const job = await call(`/matches/${match.id}/analysis/jobs`, { request_id: crypto.randomUUID() });
  const code =
    "import sys,json\nfrom io import BytesIO\nfrom PIL import Image\nfrom test_analysis_exchange import result_zip\njob=json.load(sys.stdin)\nb=BytesIO();Image.new('RGB',(180,240),'#b5d7c9').save(b,format='JPEG')\ndef mutate(m,r,t,c):\n t['groups']=[{'track_ids':[1,2],'links':[]}]\n t['tracks'][0]['thumb']='thumbs/1.jpg'\nsys.stdout.buffer.write(result_zip(job,mutate=mutate,extras={'thumbs/1.jpg':b.getvalue()}))";
  const generated = spawnSync('../.venv/bin/python', ['-c', code], {
    input: JSON.stringify(job),
    env: { ...process.env, PYTHONPATH: '../tests' },
  });
  expect(generated.status, generated.stderr.toString()).toBe(0);
  const imported = await page.request.post(`/api/v1/matches/${match.id}/analysis/imports`, {
    headers: { ...headers, 'X-Request-ID': crypto.randomUUID() },
    multipart: { file: { name: 'synthetic.zip', mimeType: 'application/zip', buffer: generated.stdout } },
  });
  expect(imported.ok(), await imported.text()).toBe(true);
  let run = await imported.json();
  const base = `/matches/${match.id}/analysis/runs/${run.id}`;
  run = await call(
    `${base}/assignments`,
    {
      request_id: crypto.randomUUID(),
      expected_revision: run.revision,
      side_map: { A: 'home', B: 'away' },
      assignments: [],
    },
    'PUT',
  );
  await page.goto(`/matches/${match.id}`);
  await matchTask(page, 'Проверка').click();
  await page.getByText('Эпизоды и проверка командами', { exact: true }).click();
  await page.getByRole('button', { name: `Выдать проверку ${teams[0].name}`, exact: true }).click();
  await expect(page.getByText('У капитана', { exact: true })).toHaveCount(1);
  await page.getByRole('button', { name: `Выдать проверку ${teams[1].name}`, exact: true }).click();
  await expect(page.getByText('У капитана', { exact: true })).toHaveCount(2);
  const tasks = (await call(`${base}/team-review-tasks`, undefined, 'GET')).items;
  const ht = tasks.find((t: { side: string }) => t.side === 'home'),
    at = tasks.find((t: { side: string }) => t.side === 'away');
  expect((await caps[0].request.get(`/api/v1/captain/identity-tasks/${at.id}`)).status()).toBe(404);
  expect((await caps[0].request.get(`/api/v1/captain/identity-tasks/${ht.id}/tracks/3/thumbnail`)).status()).toBe(404);
  const guest = await browser.newContext();
  expect((await guest.request.get(`/api/v1/public/matches/${match.id}/analysis`)).status()).toBe(404);
  for (let i = 0; i < 2; i++) {
    const cap = caps[i],
      t = i ? at : ht;
    await cap.goto(`/captain/identity-tasks/${t.id}`);
    await expect(cap.getByText('Определено 0 из 1', { exact: true })).toBeVisible();
    if (i) await expect(cap.getByText('Кадр отсутствует', { exact: true })).toBeVisible();
    else await expect(cap.getByRole('img', { name: 'Кадр фрагмента 1', exact: true })).toBeVisible();
    await cap.getByLabel(`Игрок группы ${i ? '3' : '1,2'}`, { exact: true }).selectOption(people[i].id);
    await cap.getByRole('button', { name: 'Сохранить решения', exact: true }).click();
    await expect(cap.getByRole('button', { name: 'Подтвердить игроков своей команды', exact: true })).toBeEnabled();
    await cap.reload();
    await expect(cap.getByText('Определено 1 из 1', { exact: true })).toBeVisible();
    if (!i) {
      let lose = true;
      const bodies: string[] = [];
      await cap.route(`**/captain/identity-tasks/${t.id}/confirm`, async (route) => {
        bodies.push(route.request().postData()!);
        if (lose) {
          lose = false;
          await route.fetch();
          await route.abort('failed');
        } else await route.continue();
      });
      await cap.getByRole('button', { name: 'Подтвердить игроков своей команды', exact: true }).click();
      await cap.getByRole('button', { name: 'Повторить отправку', exact: true }).click();
      expect(bodies[0]).toBe(bodies[1]);
    } else await cap.getByRole('button', { name: 'Подтвердить игроков своей команды', exact: true }).click();
    await expect(cap.getByRole('heading', { name: 'Команда подтверждена самостоятельно', exact: true })).toBeVisible();
    expect((await guest.request.get(`/api/v1/public/matches/${match.id}/analysis`)).status()).toBe(404);
    if (!i) {
      const current = await call(base, undefined, 'GET');
      const frozen = await page.request.post('/api/v1' + base + '/confirm', {
        headers,
        data: {
          request_id: crypto.randomUUID(),
          expected_revision: current.revision,
          expected_analysis_revision: current.analysis_revision,
        },
      });
      expect(frozen.status()).toBe(409);
    }
  }
  for (const width of [1440, 390]) {
    await caps[0].setViewportSize({ width, height: 900 });
    expect(await caps[0].evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await caps[0].screenshot({ path: `test-results/captain-identity-${width}.png`, fullPage: true });
  }
  await page.reload();
  await page.getByText('Эпизоды и проверка командами', { exact: true }).click();
  await expect(page.getByText('Игроки обеих команд подтверждены', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Сохранить разметку игроков', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Результат обработки', exact: true })).toBeVisible();
  expect((await guest.request.get(`/api/v1/public/matches/${match.id}/analysis`)).status()).toBe(404);
  await page.getByRole('button', { name: 'Опубликовать статистику', exact: true }).click();
  await expect(page.getByText('Аналитика на сайте', { exact: true })).toBeVisible();
  expect((await guest.request.get(`/api/v1/public/matches/${match.id}/analysis`)).status()).toBe(200);
  const published = await call(base, undefined, 'GET');
  const review = await call(base + '/reviews', {
    request_id: crypto.randomUUID(),
    expected_revision: published.revision,
    expected_analysis_revision: published.analysis_revision,
  });
  expect(review.identity_workflow).toBe('team');
  const next = await call(`/matches/${match.id}/analysis/runs/${review.id}/team-review-tasks`, {
    request_id: crypto.randomUUID(),
    expected_run_revision: review.revision,
    team_id: teams[0].id,
  });
  await caps[0].goto(`/captain/identity-tasks/${next.id}`);
  await expect(caps[0].getByLabel('Игрок группы 1,2', { exact: true })).toBeVisible();
  await call(`/teams/${teams[0].id}/captain-grants/${grants[0].id}/revoke`, {
    request_id: crypto.randomUUID(),
    reason: 'Смена капитана при открытой вкладке',
  });
  await caps[0].getByLabel('Игрок группы 1,2', { exact: true }).selectOption(people[0].id);
  await caps[0].getByRole('button', { name: 'Сохранить решения', exact: true }).click();
  await expect(
    caps[0].getByText('Ввод сохранён на этом устройстве. Обновите данные и сравните их перед повтором.', {
      exact: true,
    }),
  ).toBeVisible();
  expect((await caps[0].request.get(`/api/v1/captain/identity-tasks/${next.id}/tracks/1/thumbnail`)).status()).toBe(
    404,
  );
  await contexts[1].clearCookies();
  await caps[1].goto(`/captain/identity-tasks/${at.id}`);
  await expect(caps[1]).toHaveURL(/captain\/login/);
  expect((await (await guest.request.get(`/api/v1/public/matches/${match.id}/analysis`)).json()).run_id).toBe(run.id);
  for (const context of [...contexts, guest]) await context.close();
});
