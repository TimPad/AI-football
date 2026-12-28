# Liquid Glass UI 4.0.7

Liquid Glass включён вместе с [дизайном ВШЭ](../hse/README.md) в календаре,
навигации турнира и матча, плеере повторов и в обоих кабинетах. Эффекты загружаются
отдельным модулем. Ссылки и кнопки работают до его загрузки и при отключённой
прозрачности. На телефонах фильтр статуса остаётся в окне «Фильтры».

Для проверки плеера добавьте `?replay=1` к адресу матча. Нужна зрительская сборка
с `VITE_STATIC_SITE=1`, `VITE_REPLAY_PACK` и ресурсами повторов. Матч должен
быть завершён, а версия опубликованного протокола должна совпадать с версией в пакете.
Без WebGL2 выделение разделов и кнопок работает через CSS. Для самой 3D-сцены
по-прежнему нужен WebGL2.

Семь исходных файлов для `GlassLayer`, `GlassLens` и `GlassTabs` из
[bilalgursen/liquid-glass](https://github.com/bilalgursen/liquid-glass/tree/64e81488d06060c6e5d3a4625a25d8fcf31afc0b/src/components/liquid-glass)
используются с одной адаптацией. В `glass-layer.tsx` цвет рамки клавиатурного фокуса
берётся из темы приложения через `var(--focus)`. Эту правку нужно сохранять при обновлении.
Лицензия MIT приведена в LICENSE, дополнительные уведомления есть в glass-surface.tsx.
Для обновления сверить версии двух пакетов UI SDK из [реестра](https://liquidglass.onemorethink.dev/r/liquid-glass.json)
и заменить файлы вместе. Стили находятся в `components/glass-switch.css`, `features/public/match-center/calendar-glass.css`
и `features/public/match-glass.css`.
