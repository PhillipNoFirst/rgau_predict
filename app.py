from flask import Flask, render_template, request, jsonify
from datetime import datetime
import os
from model import Model, RGAU_MSHA_ID, BEST_PARAMS
from db_manager import *

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
model = Model(
    games_path=os.path.join(DATA_DIR, 'games_clean1.csv'),
    teams_path=os.path.join(DATA_DIR, 'chempionaty_vyshaya_liga_komandy_dodelany_2.xlsx'),
)

# Наша команда
OUR_ID = RGAU_MSHA_ID
OUR_NAME = model.teams_dict.get(OUR_ID, 'РГАУ-МСХА')


@app.route('/')
def index():
    teams = [t for t in model.all_teams() if t['id'] != OUR_ID]
    return render_template(
        'index.html',
        our_name=OUR_NAME,
        teams=teams,
        today=datetime.today().strftime('%Y-%m-%d'),
    )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    payload = request.get_json(force=True)
    opponent_id = int(payload['opponent_id'])
    venue = payload['venue']           # 'home' | 'away'
    match_date = pd_to_datetime(payload.get('match_date'))

    if venue == 'home':
        home_id, away_id = OUR_ID, opponent_id
    else:
        home_id, away_id = opponent_id, OUR_ID

    res = model.predict(home_id, away_id, match_date)

    # Разворачиваем вероятности в терминах нашей команды
    if venue == 'home':
        p_win, p_draw, p_loss = res['H'], res['D'], res['A']
    else:
        p_win, p_draw, p_loss = res['A'], res['D'], res['H']

    our_recent   = model.team_recent_matches(OUR_ID, 5)
    their_recent = model.team_recent_matches(opponent_id, 5)

    return jsonify({
        'venue': venue,
        'match_date': match_date.strftime('%Y-%m-%d'),
        'pred_label': {'H': 'Победа хозяев', 'D': 'Ничья', 'A': 'Победа гостей'}[res['pred']],
        'our_outcome': 'win' if (res['pred'] == 'H' and venue == 'home')
                       or (res['pred'] == 'A' and venue == 'away')
                       else ('draw' if res['pred'] == 'D' else 'loss'),
        'probabilities': {
            'win':  round(p_win, 4),
            'draw': round(p_draw, 4),
            'loss': round(p_loss, 4),
        },
        'diff': res['diff'],
        'our_stats': res['home_stats'] if venue == 'home' else res['away_stats'],
        'their_stats': res['away_stats'] if venue == 'home' else res['home_stats'],
        'our_form':   res['home_form'] if venue == 'home' else res['away_form'],
        'their_form': res['away_form'] if venue == 'home' else res['home_form'],
        'our_recent': our_recent,
        'their_recent': their_recent,
        'our_name': OUR_NAME,
        'opponent_name': model.teams_dict.get(opponent_id, '?'),
    })


def pd_to_datetime(s):
    if not s:
        return datetime.today()
    try:
        return datetime.strptime(s, '%Y-%m-%d')
    except ValueError:
        return datetime.today()


if __name__ == '__main__':
    app.run(debug=True, port=5000)