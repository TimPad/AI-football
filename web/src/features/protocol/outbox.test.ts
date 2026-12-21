import { expect, it } from 'vitest';
import { ApiError } from '../../api/client';
import type { Match } from '../../api/domain';
import { BrowserOutbox, createCommandQueue, MemoryOutbox } from './outbox';

const view = { revision: 4, id: 'match' } as Match;
const goal = {
  kind: 'add_event' as const,
  payload: { event: { id: crypto.randomUUID(), kind: 'goal' as const, side: 'home' as const } },
};
it('retries a lost response with unchanged key, body and revision', async () => {
  const store = new MemoryOutbox();
  const sent: unknown[] = [];
  const queue = createCommandQueue({
    matchId: 'match',
    adminId: 'admin',
    view,
    store,
    send: async (c) => {
      sent.push(structuredClone(c));
      if (sent.length === 1) throw new ApiError('network', 'lost');
      return { ...view, revision: 5 };
    },
    refresh: async () => ({ ...view, revision: sent.length ? 7 : 4 }),
  });
  await expect(queue.enqueue(goal)).rejects.toThrow('lost');
  expect(queue.items[0].state).toBe('uncertain');
  await queue.retry();
  expect(sent[0]).toMatchObject({ requestId: queue.lastRequestId, expectedRevision: 4, payload: goal.payload });
  expect(sent[1]).toMatchObject(sent[0] as object);
  expect(queue.items).toEqual([]);
  expect(queue.view.revision).toBe(7);
});
it('stops on conflict and only explicit replacement gets new id and revision', async () => {
  const store = new MemoryOutbox();
  let conflict = true;
  const sent: { requestId: string; expectedRevision: number | null }[] = [];
  const queue = createCommandQueue({
    matchId: 'match',
    adminId: 'admin',
    view,
    store,
    send: async (c) => {
      sent.push(c);
      if (conflict) throw new ApiError('revision', 'changed', {}, 6, 409);
      return { ...view, revision: 7 };
    },
    refresh: async () => ({ ...view, revision: 6 }),
  });
  await expect(queue.enqueue(goal)).rejects.toThrow();
  await queue.retry();
  expect(sent).toHaveLength(1);
  expect(queue.items[0].payload).toEqual(goal.payload);
  conflict = false;
  await queue.resolveConflict('replace');
  expect(sent[1].requestId).not.toBe(sent[0].requestId);
  expect(sent[1].expectedRevision).toBe(6);
});
it('only one queue sends from a shared store', async () => {
  const store = new MemoryOutbox();
  let calls = 0;
  const opts = {
    matchId: 'match',
    adminId: 'admin',
    view,
    store,
    send: async () => {
      calls++;
      return view;
    },
    refresh: async () => view,
  };
  const a = createCommandQueue(opts);
  const b = createCommandQueue(opts);
  await a.enqueue(goal);
  await expect(b.enqueue(goal)).rejects.toThrow('другом окне');
  expect(calls).toBe(1);
  a.dispose();
  await b.retry();
  expect(b.blocked).toBe(false);
});
it('corrupt storage is preserved for export and never treated as commands', () => {
  const store = new BrowserOutbox({ getItem: () => '{broken', setItem: () => {}, removeItem: () => {} });
  expect(store.load('match', 'admin')).toEqual([]);
  expect(store.error).toContain('Повреждена');
  expect(store.raw).toBe('{broken');
});
it('quota failure keeps an honest memory copy', () => {
  const store = new BrowserOutbox({
    getItem: () => null,
    setItem: () => {
      throw new Error('quota');
    },
    removeItem: () => {},
  });
  store.save('match', 'admin', []);
  expect(store.error).toContain('Локальная копия недоступна');
});

it('does not rebase a full lineup replacement on an unseen revision', async () => {
  const queue = createCommandQueue({
    matchId: 'match',
    adminId: 'admin',
    view,
    store: new MemoryOutbox(),
    refresh: async () => ({ ...view, revision: 7 }),
    send: async (c) => {
      expect(c.expectedRevision).toBe(4);
      throw new ApiError('conflict', 'changed', {}, 7, 409);
    },
  });
  await expect(queue.enqueue({ kind: 'set_lineup', payload: { players: [] } })).rejects.toThrow('changed');
  expect(queue.items[0].state).toBe('conflict');
  expect(queue.view.revision).toBe(7);
});
