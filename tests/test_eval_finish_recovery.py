import pytest
from scripts.eval_finish_recovery import compare


def test_event_time_and_both_players_are_required_for_an_assist():
    ref = dict(
        kind='goal',
        side='away',
        ms=4000,
        board_ms=17000,
        scorer=8,
        assist=6,
        assist_alt=[3],
        assist_ms=2000,
        assist_status='yes',
    )
    prediction = dict(side='away', board_ms=17000, track_id=8, assist_track_id=3, assist_ms=2300, at_ms=4500)
    ledger = dict(run_id='x', finish_review=[prediction], rows=[])
    review = dict(run_id='x', rows=[ref])
    assert compare(ledger, review)['rows'][0]['assist'] == 'tp'
    prediction['at_ms'] = 6000
    assert compare(ledger, review)['rows'][0]['assist'] == 'fp'
    assert compare(ledger, review)['rows'][0]['scorer'] == 'fp'
    prediction['side'] = 'home'
    output = compare(ledger, review)
    assert output['rows'][0]['scorer'] == 'miss'
    assert len(output['unreviewed']['goals']) == 1
    with pytest.raises(ValueError):
        compare(ledger, dict(review, run_id='y'))


def test_save_contact_and_identity_scored_separately():
    row = dict(kind='save', side='home', start_ms=1200, track_id=4, skip=None)
    ledger = dict(run_id='x', rows=[row, dict(row, skip='stoppage_or_replay')], finish_review=[])
    ref = dict(kind='save', side='home', ms=1000, track=2, status='yes')
    review = dict(run_id='x', rows=[ref])
    stats = compare(ledger, review)['sides']['home']
    assert stats['save'] == {'tp': 1} and stats['keeper'] == {'fp': 1}
    ref['status'] = 'uncertain'
    assert compare(ledger, review)['rows'][0]['save'] == 'uncertain'
    ref['status'] = 'no'
    assert compare(ledger, review)['rows'][0]['save'] == 'fp'
    ledger['rows'].append(dict(row, start_ms=1100))
    with pytest.raises(ValueError):
        compare(ledger, review)
