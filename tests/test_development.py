from exw.data.development import partition, reconcile
from scripts.check_release import restricted


def test_conflicts_and_test_names_are_not_first_row_wins():
    items = [dict(filename='A.jpg', farm_label='healthy'),
             dict(filename='a.JPG ', farm_label='other_condition'),
             dict(filename='LOCKED.jpg', farm_label='healthy')]
    for order in (items, reversed(items)):
        [row] = list(reconcile(order, {'locked.jpg'}))
        assert row['reason'] == 'conflict_farm_label' and not row['farm_label']


def test_historical_site_through_same_date_and_near_duplicate_is_excluded():
    def frame(site, date, phash=''):
        return dict(site_id=site, date=date, phash=phash, farm_label='healthy', reason='')

    old = dict(frame('old', '1'), historical=True)
    linked = [frame('old', '2'), frame('new', '2', 'f0'), frame('another', '3', 'f1')]
    fresh = [frame('independent', '4'), frame('independent', '5'), frame('last', '6')]
    partition([old, *linked, *fresh])
    assert all(r['split'] == 'quarantine' for r in linked)
    assert fresh[0]['split'] == fresh[1]['split']
    assert {r['split'] for r in fresh} == {'train', 'val'}


def test_single_source_cannot_supply_independent_validation():
    rows = [dict(site_id='one', reason='', farm_label='healthy') for _ in range(3)]
    partition(rows)
    assert all(r['split'] == 'quarantine' for r in rows)


def test_new_data_paths_are_private_by_default():
    assert restricted('data/real_batch_v3/images/frame.jpg')
    assert restricted('data/manifests/other.csv')
    assert restricted('scratch/model.TFLITE')
    assert not restricted('data/schema/metadata_template.csv')
