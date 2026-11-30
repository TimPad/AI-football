import { type FormEvent, useEffect, useRef, useState } from 'react';
import { ApiError, api } from '../../api/client';
import type { components } from '../../api/types';
import { ErrorBox, Field, Loading, useLoad } from '../../components/ui';

type Queue = components['schemas']['VideoQueueView'];
type Task = components['schemas']['VideoTaskView'];

export function VideoUpload({
  matchId,
  onReady,
}: {
  matchId: string;
  onReady: (runId: string, select: boolean) => void;
}) {
  const path = `/matches/${matchId}/analysis/videos`;
  const state = useLoad(() => api<Queue>(path), matchId);
  const [file, setFile] = useState<File>();
  const [error, setError] = useState<unknown>();
  const [sending, setSending] = useState(false);
  const request = useRef<string | undefined>(undefined);
  const seenProcessing = useRef(false);
  const notified = useRef<string | undefined>(undefined);
  const task = state.data?.task;
  const processing = task?.status === 'queued' || task?.status === 'processing';

  useEffect(() => {
    if (!processing) return;
    seenProcessing.current = true;
    const timer = window.setTimeout(state.reload, 3000);
    return () => window.clearTimeout(timer);
  }, [processing, task, state.error, state.reload]);

  useEffect(() => {
    if (task?.status === 'ready' && task.run_id && task.id !== notified.current) {
      notified.current = task.id;
      // An already processed upload may coexist with a later ZIP import or a version opened by link.
      onReady(task.run_id, seenProcessing.current);
      seenProcessing.current = false;
    }
  }, [task, onReady]);

  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!file || !state.data || sending) return;
    setError(undefined);
    if (file.size > state.data.max_bytes) {
      setError(Error('Видео превышает допустимый размер.'));
      return;
    }
    const form = new FormData();
    form.set('file', file);
    request.current ??= crypto.randomUUID();
    setSending(true);
    try {
      const task = await api<Task>(path, { method: 'POST', body: form, headers: { 'X-Request-ID': request.current } });
      state.setData({ ...state.data, task });
      request.current = undefined;
      setFile(undefined);
    } catch (e) {
      setError(e);
      if (e instanceof ApiError && e.status >= 400 && e.status < 500) state.reload();
    } finally {
      setSending(false);
    }
  }

  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  return (
    <>
      {state.data.enabled && !processing && (
        <form className="video-upload-form" onSubmit={upload}>
          <Field label="Запись матча (MP4)">
            <input
              type="file"
              accept=".mp4,video/mp4"
              required
              disabled={sending}
              onChange={(e) => {
                setFile(e.target.files?.[0]);
                request.current = undefined;
                setError(undefined);
              }}
            />
          </Field>
          <button className="primary" disabled={!file || sending}>
            {sending ? 'Загружаем…' : 'Загрузить и обработать'}
          </button>
        </form>
      )}
      {!state.data.enabled && !task && <p className="muted">Загрузите пакет готового анализа ниже.</p>}
      {(task || sending) && (
        <p role="status">
          {sending
            ? 'Загружаем запись…'
            : task?.status === 'queued'
              ? 'Запись в очереди на обработку. Эту страницу можно закрыть.'
              : task?.status === 'processing'
                ? 'Обрабатываем запись. Эту страницу можно закрыть.'
                : task?.status === 'ready'
                  ? 'Запись обработана. Проверьте игроков.'
                  : 'Обработка не завершилась. Загрузите файл ещё раз.'}
        </p>
      )}
      <ErrorBox error={error || task?.error || state.error} />
      {state.error != null && <button onClick={state.reload}>Проверить статус</button>}
    </>
  );
}
