"""
Логика прогнозирования матчей. Всё, что нужно для работы модели,
собрано здесь, чтобы ноутбук и Flask использовали один и тот же код.
"""
import json
import os

import pandas as pd
import numpy as np
from db_manager import load_data  # Импортируем нашу новую функцию
from functools import lru_cache

# ---------- Константы ----------
LEAGUE_AVG_PPG = 1.3
K_SMOOTH = 5


# ---------- Параметры: дефолт + загрузка из JSON ----------
_DEFAULT_PARAMS = {
    'sigma': 0.4,
    'max_draw': 0.22,
    'scale': 1.0,
    'home_bonus': 0.0,
    'w_ppg': 0.5,
    'w_gd': 0.2,
    'w_form': 0.3,
}

# Файл ищется рядом с model.py — туда же optimize_params.py сохраняет результат
_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_params.json')


def _load_best_params(path=_PARAMS_PATH):
    """Читает best_params.json. При любой проблеме — возвращает дефолт."""
    if not os.path.exists(path):
        return dict(_DEFAULT_PARAMS)
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return dict(_DEFAULT_PARAMS)

    # Оставляем только известные ключи, неизвестные игнорируем
    params = dict(_DEFAULT_PARAMS)
    for k in _DEFAULT_PARAMS:
        if k in data:
            params[k] = float(data[k])
    return params


BEST_PARAMS = _load_best_params()

RGAU_MSHA_ID = 42


# ---------- Загрузка данных ----------
class Model:
    def __init__(self, games_path=None, teams_path=None):
        # 1. Загружаем данные (из БД или из файлов через fallback)
        self.games_df, self.teams_df = load_data()

        # 2. Настраиваем основной DataFrame (self.df)
        # ВАЖНО: Добавляем parse_dates, чтобы даты остались правильного формата
        self.df = self.games_df.copy()
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])

        # Обработка колонки time (как было у вас)
        if 'time' in self.df.columns:
            self.df['time'] = self.df['time'].astype(str).replace('nan', np.nan)

        # 3. Настраиваем словарь команд
        # Важно: в вашем старом коде Excel читался с sheet_name='teams'.
        # Если в БД лежит просто таблица, она читается целиком.
        # Если колонки в БД называются так же (id_team, team_name), то этот код сработает.
        self.teams_dict = self.teams_df.set_index('id_team')['team_name'].to_dict()

        # 4. Высчитываем результат, если его нет
        if 'result' not in self.df.columns:
            self.df['result'] = self.df.apply(self._match_result, axis=1)

        # 5. Добавляем имена команд
        self.df['home_team_name'] = self.df['home_team'].map(self.teams_dict)
        self.df['away_team_name'] = self.df['away_team'].map(self.teams_dict)

    @staticmethod
    def _match_result(row):
        if row['home_goals'] > row['away_goals']:
            return 'H'
        if row['home_goals'] < row['away_goals']:
            return 'A'
        return 'D'

    # ---------- Статистика команды до даты ----------
    def team_stats_before(self, team_id, before_date):
        mask = (
            ((self.df['home_team'] == team_id) | (self.df['away_team'] == team_id)) &
            (self.df['date'] < before_date)
        )
        sub = self.df[mask]
        if len(sub) == 0:
            return {'matches': 0, 'wins': 0, 'draws': 0, 'losses': 0,
                    'goals_for': 0, 'goals_against': 0, 'goal_diff': 0,
                    'points': 0, 'ppg': 0.0,
                    'avg_goals_for': 0.0, 'avg_goals_against': 0.0}

        wins = draws = losses = gf = ga = 0
        for _, row in sub.iterrows():
            is_home = row['home_team'] == team_id
            tg = row['home_goals'] if is_home else row['away_goals']
            og = row['away_goals'] if is_home else row['home_goals']
            gf += tg; ga += og
            if tg > og: wins += 1
            elif tg == og: draws += 1
            else: losses += 1
        n = len(sub)
        pts = wins * 3 + draws
        return {'matches': n, 'wins': wins, 'draws': draws, 'losses': losses,
                'goals_for': gf, 'goals_against': ga, 'goal_diff': gf - ga,
                'points': pts,
                'ppg': pts / n if n else 0.0,
                'avg_goals_for': gf / n if n else 0.0,
                'avg_goals_against': ga / n if n else 0.0}

    def team_form_last_n(self, team_id, before_date, n=5):
        mask = (
            ((self.df['home_team'] == team_id) | (self.df['away_team'] == team_id)) &
            (self.df['date'] < before_date)
        )
        sub = self.df[mask].sort_values('date').tail(n)
        if len(sub) == 0:
            return {'form_points': 0, 'form_gf': 0, 'form_ga': 0}
        pts = gf = ga = 0
        for _, row in sub.iterrows():
            is_home = row['home_team'] == team_id
            tg = row['home_goals'] if is_home else row['away_goals']
            og = row['away_goals'] if is_home else row['home_goals']
            gf += tg; ga += og
            if tg > og: pts += 3
            elif tg == og: pts += 1
        return {'form_points': pts, 'form_gf': gf, 'form_ga': ga}

    def smoothed_ppg(self, stats):
        return (stats['points'] + K_SMOOTH * LEAGUE_AVG_PPG) / (stats['matches'] + K_SMOOTH)

    def smoothed_goal_diff(self, stats):
        return stats['goal_diff'] / (stats['matches'] + K_SMOOTH)

    # ---------- Прогноз ----------
    def predict(self, home_id, away_id, match_date, params=None):
        p = params or BEST_PARAMS
        h = self.team_stats_before(home_id, match_date)
        a = self.team_stats_before(away_id, match_date)
        fh = self.team_form_last_n(home_id, match_date, n=5)
        fa = self.team_form_last_n(away_id, match_date, n=5)

        form_diff = (fh['form_points'] - fa['form_points']) / 5.0

        diff = (
            p['w_ppg']  * (self.smoothed_ppg(h) - self.smoothed_ppg(a))
            + p['w_gd'] * (self.smoothed_goal_diff(h) - self.smoothed_goal_diff(a))
            + p['w_form'] * form_diff
            + p['home_bonus']
        )

        p_home_raw = 1 / (1 + np.exp(-diff * p['scale']))
        p_away_raw = 1 / (1 + np.exp( diff * p['scale']))
        p_draw_raw = p['max_draw'] * np.exp(-(diff / p['sigma']) ** 2)

        total = p_home_raw + p_away_raw + p_draw_raw
        p_home = p_home_raw / total
        p_away = p_away_raw / total
        p_draw = p_draw_raw / total

        pred = max([('H', p_home), ('D', p_draw), ('A', p_away)],
                   key=lambda x: x[1])[0]

        return {
            'H': round(float(p_home), 4),
            'D': round(float(p_draw), 4),
            'A': round(float(p_away), 4),
            'pred': pred,
            'diff': round(float(diff), 4),
            'home_stats': h,
            'away_stats': a,
            'home_form': fh,
            'away_form': fa,
        }

    # ---------- Справочники для UI ----------
    def all_teams(self):
        """Список команд, у которых есть хотя бы один матч в истории."""
        ids = set(self.df['home_team']).union(set(self.df['away_team']))
        return sorted(
            [{'id': int(i), 'name': self.teams_dict.get(i, f'Team {i}')}
             for i in ids],
            key=lambda x: x['name']
        )

    def team_recent_matches(self, team_id, n=5):
        """Последние n матчей команды (для отображения формы в UI)."""
        mask = (self.df['home_team'] == team_id) | (self.df['away_team'] == team_id)
        sub = self.df[mask].sort_values('date').tail(n).iloc[::-1]
        out = []
        for _, r in sub.iterrows():
            is_home = r['home_team'] == team_id
            tg = int(r['home_goals'] if is_home else r['away_goals'])
            og = int(r['away_goals'] if is_home else r['home_goals'])
            if tg > og: outcome = 'W'
            elif tg == og: outcome = 'D'
            else: outcome = 'L'
            out.append({
                'date': r['date'].strftime('%Y-%m-%d'),
                'opponent': self.teams_dict.get(
                    r['away_team'] if is_home else r['home_team'], '?'),
                'home': is_home,
                'score': f'{tg}:{og}',
                'outcome': outcome,
            })
        return out