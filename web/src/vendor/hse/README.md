# HSE Design System 1.5.0

Сайт зрителя, кабинеты организатора и капитана, формы входа и протоколы
используют дизайн ВШЭ по умолчанию. Настройка в адресе не требуется.
Инструмент разметки матча загружает те же токены и шрифт с локального сервера.

Переменные `:root` из `assets/styles/hse-tokens.css` взяты из [hse-design-system](https://github.com/kotkota/hse-skills/tree/15ff06d63c6292153bb8b25ef92819f5099bbf56/skills/hse-design-system).
Из таблицы стилей шрифтов оставлены три начертания HSE Sans. Файлы WOFF2
[Regular](https://www.hse.ru/f/src/global/fonts/HSESans-Regular.woff2),
[SemiBold](https://www.hse.ru/f/src/global/fonts/HSESans-SemiBold.woff2)
и [Bold](https://www.hse.ru/f/src/global/fonts/HSESans-Bold.woff2)
раздаются вместе с приложением. Шрифты — материалы НИУ ВШЭ.
Правила применения приведены в [брендбуке](https://www.hse.ru/info/brandbook/).

Связь с переменными приложения, контраст подписей и адаптация для тёмной темы
описаны в `styles/tokens.css`. Системные настройки контрастности
и уменьшения прозрачности отключают эффекты стекла. Цвета формы и поля
в самих 3D-эпизодах задаёт движок повтора.
