from __future__ import annotations

import calendar
import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import feedparser
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN

from app import categories, db, llm

# Используется только для разового засева пустой таблицы feeds.
# После первого запуска источник правды — таблица, не этот словарь.
SEED_FEEDS = {
    'BBC News': 'https://feeds.bbci.co.uk/news/rss.xml',
    'The Guardian': 'https://www.theguardian.com/world/rss',
    'The New York Times': 'https://rss.nytimes.com/services/xml/rss/nyt/World.xml',
    'Fox News': 'https://moxie.foxnews.com/google-publisher/latest.xml',
    'NBC News': 'https://feeds.nbcnews.com/nbcnews/public/news',
    'Sky News': 'https://feeds.skynews.com/feeds/rss/home.xml',
    'Tagesschau': 'https://www.tagesschau.de/xml/rss2/',
    'France 24': 'https://www.france24.com/en/rss',
    'Al Jazeera English': 'https://www.aljazeera.com/xml/rss/all.xml',
    'Deutsche Welle': 'https://rss.dw.com/rdf/rss-en-all',
    'Euronews': 'https://www.euronews.com/rss?level=theme&name=news',
    'NPR News': 'https://feeds.npr.org/1001/rss.xml',
    'РБК': 'https://rssexport.rbc.ru/rbcnews/news/30/full.rss',
}

RSS_TIMEOUT = 6
# После неудачного прогона следующая попытка — не раньше чем через столько минут,
# чтобы при стабильной ошибке не тратить LLM-кредиты на каждом 20-минутном тике.
FAILED_RETRY_MINUTES = 60
SIMILARITY_THRESHOLD = 0.60
# Сколько самых свежих статей из окна lookback_hours берётся в группировку.
# При 200 окно 36 ч фактически сжималось до ~11 ч (за 36 ч ~600 статей);
# с 23 лентами за 36 ч набирается ~1100–1450 (ноябрь 2026), отсюда запас.
MAX_ARTICLES = 2500
# Категории и их описания — в app/categories.py.
EMBEDDING_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'
HEADERS = {'User-Agent': 'NewsResearchAgent/0.2'}
# Только для пометки articles.is_sport / sport_words (статистика). Из анализа
# спорт больше не исключается: это категория sport, скрывается в приложении.
# Слова вроде league/match давали ложные срабатывания на политике.
SPORT_WORDS = (
    'sport', 'sports', 'football', 'soccer', 'basketball', 'baseball',
    'hockey', 'tennis', 'golf', 'cricket', 'rugby', 'boxing', 'mma',
    'olympic', 'championship', 'league', 'match', 'tournament', 'athlete',
    'nba', 'nfl', 'nhl', 'mlb', 'wimbledon', 'super bowl', 'world cup',
    'fußball', 'fussball', 'bundesliga', 'calcio', 'fútbol', 'futbol',
    'спорт', 'футбол', 'баскетбол', 'хоккей', 'теннис', 'бокс',
    'олимпиад', 'чемпионат', 'матч', 'турнир', 'спортсмен', 'формула-1',
)


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {'script', 'style'}:
            self.ignored += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {'script', 'style'} and self.ignored:
            self.ignored -= 1

    def handle_data(self, data: str) -> None:
        if not self.ignored:
            self.parts.append(data)

    def text(self) -> str:
        return ' '.join(self.parts)


def log(message: str) -> None:
    print(message, flush=True)


# ---------- Настройки и ленты из БД ----------

def load_settings(conn: Any) -> dict[str, Any]:
    # Дефолты и чтение таблицы — в db.py, их использует и API (/meta).
    return db.load_settings(conn)


def cleanup_old_data(conn: Any, days: int) -> None:
    """Удаляет сюжеты, статьи и записи runs старше days дней.

    story_articles чистится каскадом. Место после удаления переиспользует
    autovacuum PostgreSQL, ручной VACUUM не нужен.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    deleted = {}
    for table in ('stories', 'articles', 'runs'):
        column = 'started_at' if table == 'runs' else 'created_at'
        cursor = conn.execute(
            f'DELETE FROM {table} WHERE {column} < %s', (cutoff,),
        )
        deleted[table] = cursor.rowcount
    conn.commit()
    log(f'Очистка старше {days} дн.: сюжетов {deleted["stories"]}, '
        f'статей {deleted["articles"]}, прогонов {deleted["runs"]}')


def load_feeds(conn: Any) -> dict[str, str]:
    rows = conn.execute(
        'SELECT name, url FROM feeds WHERE enabled ORDER BY id',
    ).fetchall()
    if rows:
        return {row['name']: row['url'] for row in rows}
    log('Таблица feeds пуста — засеваю стартовым списком.')
    for name, url in SEED_FEEDS.items():
        conn.execute(
            '''INSERT INTO feeds (name, url) VALUES (%s, %s)
               ON CONFLICT (name) DO NOTHING''',
            (name, url),
        )
    conn.commit()
    return dict(SEED_FEEDS)


def run_requested(conn: Any) -> bool:
    row = conn.execute(
        "SELECT value FROM settings WHERE key = 'run_requested'",
    ).fetchone()
    return bool(row and row['value'] is True)


def clear_run_request(conn: Any) -> None:
    conn.execute(
        "UPDATE settings SET value = 'false', updated_at = now() "
        "WHERE key = 'run_requested'",
    )
    conn.commit()


def should_run(conn: Any, interval_hours: float) -> bool:
    if run_requested(conn):
        log('Обнаружен ручной запрос запуска (run_requested).')
        return True
    row = conn.execute(
        "SELECT finished_at FROM runs WHERE status = 'success' "
        'ORDER BY id DESC LIMIT 1',
    ).fetchone()
    if row is None or row['finished_at'] is None:
        return retry_allowed(conn)
    elapsed = datetime.now(timezone.utc) - row['finished_at']
    if elapsed >= timedelta(hours=float(interval_hours)):
        return retry_allowed(conn)
    log(f'С последнего запуска прошло {elapsed}, интервал '
        f'{interval_hours} ч. не истёк — выход.')
    return False


def retry_allowed(conn: Any) -> bool:
    """Не даёт повторять неудачный прогон чаще FAILED_RETRY_MINUTES."""
    row = conn.execute(
        'SELECT status, finished_at FROM runs ORDER BY id DESC LIMIT 1',
    ).fetchone()
    if row is None or row['status'] != 'failed' or row['finished_at'] is None:
        return True
    elapsed = datetime.now(timezone.utc) - row['finished_at']
    if elapsed >= timedelta(minutes=FAILED_RETRY_MINUTES):
        return True
    log(f'Прошлый прогон неудачен {elapsed} назад, повтор не раньше чем через '
        f'{FAILED_RETRY_MINUTES} мин. — выход.')
    return False


# ---------- Сбор статей ----------

def clean(value: str | None) -> str:
    if not value:
        return ''
    parser = TextExtractor()
    try:
        parser.feed(value)
        parser.close()
        value = parser.text()
    except Exception:
        value = re.sub(r'<[^>]+>', ' ', value)
    return re.sub(r'\s+', ' ', value).strip()


def sports(title: str, summary: str) -> list[str]:
    text = f'{title} {summary}'.casefold()
    return [word for word in SPORT_WORDS if word.casefold() in text]


def published(entry: Any) -> datetime | None:
    parsed = entry.get('published_parsed') or entry.get('updated_parsed')
    if parsed is None:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)


def entry_link(entry: Any) -> str:
    # Ссылка на саму статью — первая rel=alternate. entry.link у feedparser —
    # последняя из них, а РБК кладёт в запись блок rbc_news:related_links
    # со своими <link url=...>: тогда entry.link ведёт на старую связанную статью.
    for link in entry.get('links', []):
        if link.get('rel') == 'alternate' and link.get('href'):
            return link['href'].strip()
    return entry.get('link', '').strip()


def fetch(source: str, url: str) -> Any | None:
    try:
        request = Request(url, headers=HEADERS, method='GET')
        with urlopen(request, timeout=RSS_TIMEOUT) as response:
            feed = feedparser.parse(response.read())
    except HTTPError as error:
        log(f'[ERROR] {source}: HTTP {error.code}')
        return None
    except (URLError, TimeoutError, OSError) as error:
        log(f'[WARNING] {source}: {error}')
        return None
    if feed.bozo:
        log(f'[WARNING] {source}: {feed.bozo_exception}')
    return feed


def dedup_key(source: str, title: str, link: str) -> str:
    return link or f'{source}:{title}'


def collect_articles(conn: Any, feeds: dict[str, str], cutoff: datetime) -> None:
    for number, (source, url) in enumerate(feeds.items(), 1):
        log(f'[{number}/{len(feeds)}] Загрузка: {source}')
        feed = fetch(source, url)
        if feed is None:
            continue
        inserted = 0
        for entry in feed.entries:
            date = published(entry)
            if date is None or date < cutoff:
                continue
            title = clean(entry.get('title', 'Без заголовка')) or 'Без заголовка'
            summary = clean(entry.get('summary', ''))
            link = entry_link(entry)
            words = sports(title, summary)
            cursor = conn.execute(
                '''INSERT INTO articles
                   (dedup_key, source, title, summary, link,
                    published_at, is_sport, sport_words)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (dedup_key) DO NOTHING''',
                (
                    dedup_key(source, title, link), source, title, summary,
                    link, date, bool(words), json.dumps(words, ensure_ascii=False),
                ),
            )
            inserted += cursor.rowcount
        conn.commit()
        log(f'  Новых статей: {inserted}')


def recent_articles(conn: Any, cutoff: datetime) -> list[dict[str, Any]]:
    cursor = conn.execute(
        '''SELECT id, source, title, summary, link, published_at
           FROM articles
           WHERE published_at >= %s
           ORDER BY published_at DESC
           LIMIT %s''',
        (cutoff, MAX_ARTICLES),
    )
    rows = cursor.fetchall()
    for row in rows:
        row['summary'] = row['summary'][:1500]
    return rows


# ---------- Кластеризация и суммаризация ----------

def group_articles(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    log(f'Загрузка эмбеддингов: {EMBEDDING_MODEL}')
    started = time.monotonic()
    model = SentenceTransformer(EMBEDDING_MODEL)
    log(f'Модель загружена за {time.monotonic() - started:.1f} сек.')
    texts = [f'{item["title"]}. {item["summary"]}' for item in items]
    embeddings = model.encode(texts, normalize_embeddings=True)
    clustering = DBSCAN(
        eps=1.0 - SIMILARITY_THRESHOLD, min_samples=1, metric='cosine',
    )
    labels = clustering.fit_predict(np.asarray(embeddings))
    groups: dict[int, list[dict[str, Any]]] = {}
    for item, label in zip(items, labels):
        groups.setdefault(int(label), []).append(item)
    result = list(groups.values())
    log(f'Кластеризация завершена. Групп: {len(result)}')
    return result


def group_hash(group: list[dict[str, Any]]) -> str:
    keys = sorted(dedup_key(i['source'], i['title'], i['link']) for i in group)
    return hashlib.sha256('\n'.join(keys).encode('utf-8')).hexdigest()

def story_exists(conn: Any, group: list[dict[str, Any]]) -> bool:
    """Группа известна, если >=70% её статей уже входят в какой-либо сюжет."""
    ids = [item['id'] for item in group]
    row = conn.execute(
        '''SELECT count(DISTINCT article_id) AS n
           FROM story_articles WHERE article_id = ANY(%s)''',
        (ids,),
    ).fetchone()
    return row['n'] >= 0.7 * len(ids)


def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
    sources = sorted({item['source'] for item in group})
    materials = [
        {'source': i['source'], 'title': i['title'], 'summary': i['summary']}
        for i in group
    ]
    prompt = f'''Ты проверяешь группу новостных публикаций.
Определи, описывают ли все материалы одно событие или один сюжет.
Используй только переданные материалы и не придумывай факты.
Пиши строго на русском языке. Переводи все английские названия, термины и цитаты.
Латиницу можно оставлять только в именах собственных (названия компаний, продуктов, СМИ).
Верни только JSON:
{{
  "same_story": true,
  "title_ru": "Краткий заголовок на русском",
  "summary_ru": "Связная русская статья в 2-4 абзацах",
  "key_points_ru": ["Дополнительный факт 1"],
  "category": "politics",
  "reason": ""
}}
category — одно из значений:
{categories.prompt_description()}
Если материалы относятся к разным событиям, верни same_story=false и category=other.
Если материалы описывают одно событие, выбери для него самую подходящую категорию из списка;
other для одного события ставь только для прогнозов и сводок погоды или если не подходит ни одна.
Например: гибель людей при крушении лодки — incidents; фильм о жизни члена королевской семьи — celebrity.
reason — одна короткая фраза: почему материалы о разных событиях (если same_story=false)
или почему выбрана other (если category=other); в остальных случаях пустая строка.
Источники: {json.dumps(sources, ensure_ascii=False)}
Материалы: {json.dumps(materials, ensure_ascii=False)}'''
    log(f'Запрос LLM: {len(sources)} источников, {len(group)} статей')
    result = llm.generate(prompt)
    category = str(result.get('category', 'other'))
    same_story = bool(result.get('same_story', False))
    accepted = same_story and category in categories.ACCEPTED_CATEGORIES
    reason = str(result.get('reason') or '').strip()
    if accepted:
        rejection_reason = None
    elif not same_story:
        rejection_reason = f'Разные события: {reason}' if reason else \
            'LLM сочла материалы разными событиями.'
    else:
        rejection_reason = f'Категория {category}: {reason}' if reason else \
            f'Категория {category} не принимается.'
    return {
        'accepted': accepted,
        'title_ru': str(result.get('title_ru', 'Сюжет отклонён')),
        'summary_ru': str(result.get('summary_ru', '')),
        'key_points_ru': result.get('key_points_ru', []),
        'category': category,
        'sources': sources,
        'rejection_reason': rejection_reason,
    }


def save_story(conn: Any, hash_value: str,
               story: dict[str, Any], group: list[dict[str, Any]]) -> None:
    cursor = conn.execute(
        '''INSERT INTO stories
           (group_hash, title_ru, summary_ru, key_points_ru, category,
            accepted, rejection_reason, sources, source_count)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
           RETURNING id''',
        (
            hash_value, story['title_ru'], story['summary_ru'],
            json.dumps(story['key_points_ru'], ensure_ascii=False),
            story['category'], story['accepted'], story['rejection_reason'],
            json.dumps(story['sources'], ensure_ascii=False),
            len(story['sources']),
        ),
    )
    story_id = cursor.fetchone()['id']
    for item in group:
        conn.execute(
            '''INSERT INTO story_articles (story_id, article_id)
               VALUES (%s, %s) ON CONFLICT DO NOTHING''',
            (story_id, item['id']),
        )
    conn.commit()


# ---------- Главный цикл ----------

def main() -> None:
    conn = db.connect()
    db.init_schema(conn)
    settings = load_settings(conn)
    if not should_run(conn, settings['pipeline_interval_hours']):
        conn.close()
        return
    clear_run_request(conn)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=float(settings['lookback_hours']))
    min_sources = int(settings['min_sources'])
    cursor = conn.execute(
        "INSERT INTO runs (status) VALUES ('running') RETURNING id",
    )
    run_id = cursor.fetchone()['id']
    conn.commit()
    stats = {'accepted': 0, 'rejected': 0, 'skipped_known': 0, 'errors': 0}
    try:
        log(f'Период: {cutoff:%Y-%m-%d %H:%M} UTC - {now:%Y-%m-%d %H:%M} UTC')
        feeds = load_feeds(conn)
        log(f'Активных лент: {len(feeds)}')
        collect_articles(conn, feeds, cutoff)
        items = recent_articles(conn, cutoff)
        log(f'Статей для анализа: {len(items)}')
        groups = group_articles(items)
        eligible = [
            g for g in groups
            if len({i['source'] for i in g}) >= min_sources
        ]
        log(f'Групп из минимум {min_sources} источников: {len(eligible)}')
        for number, group in enumerate(eligible, 1):
            hash_value = group_hash(group)
            if story_exists(conn, group):
                stats['skipped_known'] += 1
                log(f'[{number}/{len(eligible)}] Уже обработана, пропуск')
                continue
            log(f'[{number}/{len(eligible)}] Анализ через LLM')
            try:
                story = summarize(group)
            except llm.ModelUnavailableError:
                raise   # конфигурационная ошибка — прерываем прогон целиком
            except RuntimeError as error:
                stats['errors'] += 1
                log(f'[WARNING] Группа пропущена: {error}')
                continue
            save_story(conn, hash_value, story, group)
            stats['accepted' if story['accepted'] else 'rejected'] += 1
        if stats['errors'] and not stats['accepted'] + stats['rejected']:
            # Ни одна группа не обработана (например, 402 от OpenRouter):
            # прогон не засчитываем, чтобы не ждать следующего полные 6 часов.
            status = 'failed'
            log('[ERROR] Все группы завершились ошибкой — прогон помечен failed.')
        else:
            status = 'success'
            try:
                cleanup_old_data(conn, db.retention_days(settings))
            except Exception as error:
                conn.rollback()
                log(f'[WARNING] Очистка старых данных не удалась: {error}')
    except Exception as error:
        status = 'failed'
        log(f'[ERROR] Пайплайн упал: {error}')
        raise
    finally:
        conn.execute(
            '''UPDATE runs SET finished_at = now(), status = %s, stats = %s
               WHERE id = %s''',
            (status, json.dumps(stats, ensure_ascii=False), run_id),
        )
        conn.commit()
        conn.close()
    log(f'Готово. Принято: {stats["accepted"]}, отклонено: {stats["rejected"]}, '
        f'пропущено известных: {stats["skipped_known"]}, ошибок: {stats["errors"]}')


if __name__ == '__main__':
    main()