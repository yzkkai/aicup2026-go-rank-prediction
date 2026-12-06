"""Game-termination ('end') columns from the v2 per-position store (Fable cross-field approach 2; spike
scripts/spikes/entropy/end_z.py, kept 11/10: blend +0.0022 on full-data CV).

One row per game_key, own player's perspective, phase slot p0 and profile-free like `own_p0_hd_val`:
  own_p0_endwin_val      HumanSL win probability of the final position (rank_3k trunk, final.parquet)
  own_p0_endscore_val    final score, clipped to [-100, 100] / 100
  own_p0_endlast_val     1.0 if the own player made the last move
  own_p0_endlen_val      game length / 300
  own_p0_endlostown_val  share of own moves played while own win (rank_3k) < 0.05 (playing on when lost)
  own_p0_endlostopp_val  share of opponent moves while own win > 0.95 (the opponent playing on when lost)
Values are fixed in advance (not tuned). Queries use the per-query mean only (aggregate._MEAN_ONLY); M1 gets the
same means (m1.query_end).
"""
import numpy as np
import pandas as pd

LOST, WON = 0.05, 0.95
WIN_PROFILE = 'rank_3k'
SCORE_CAP = 100.0
LEN_SCALE = 300.0
STATS = ('win', 'score', 'last', 'len', 'lostown', 'lostopp')        # aggregate / v2feat regexes use this list
COLUMNS = ('own_p0_endwin_val', 'own_p0_endscore_val', 'own_p0_endlast_val', 'own_p0_endlen_val',
           'own_p0_endlostown_val', 'own_p0_endlostopp_val')
POS_COLS = ['game_key', 'side', f'{WIN_PROFILE}_win']


def game_cols(pos, final, own_color):
    """pos (game_key, side, rank_3k_win in the own player's view, as v2 stores it), final (game_key, win_black,
    score_black, last_mover, n_moves), own_color (Series game_key -> 'B'/'W') -> DataFrame game_key + COLUMNS, one
    row per game of pos or final. A game without a final row has NaN final columns; without a position, NaN shares."""
    win = pos[f'{WIN_PROFILE}_win'].to_numpy(np.float64)
    own = (pos['side'] == 'own').to_numpy()
    sh = pd.DataFrame({'game_key': pos['game_key'].to_numpy(),
                       COLUMNS[4]: np.where(own, win < LOST, np.nan), COLUMNS[5]: np.where(~own, win > WON, np.nan)})
    shares = sh.groupby('game_key', sort=False)[list(COLUMNS[4:])].mean()
    fin = final.set_index('game_key')
    col = own_color.reindex(fin.index).to_numpy()
    sgn = np.where(col == 'B', 1.0, -1.0)
    wb = fin['win_black'].to_numpy(np.float64)
    ends = pd.DataFrame({COLUMNS[0]: np.where(sgn > 0, wb, 1 - wb),
                         COLUMNS[1]: np.clip(sgn * fin['score_black'].to_numpy(np.float64), -SCORE_CAP, SCORE_CAP) / SCORE_CAP,
                         COLUMNS[2]: (fin['last_mover'].to_numpy() == col).astype(float),
                         COLUMNS[3]: fin['n_moves'].to_numpy(np.float64) / LEN_SCALE}, index=fin.index)
    keys = pd.Index(pd.concat([pos['game_key'], final['game_key']]).unique(), name='game_key')
    out = pd.concat([ends.reindex(keys), shares.reindex(keys)], axis=1)[list(COLUMNS)]
    return out.astype('float32').reset_index()
