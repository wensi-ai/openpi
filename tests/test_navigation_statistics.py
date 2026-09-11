import pytest

from openpi.skill_data.navigation_statistics import aggregate, navigation_segments, segment_result


def annotation():
    return dict(meta_data={'valid_duration':[0,200]}, skill_annotation=[
        dict(skill_type=['navigation'], frame_duration=[0,60], object_id=[['radio']]),
        dict(skill_type=['uncoordinated'], frame_duration=[60,100], object_id=[['radio','table']]),
        dict(skill_type=['navigation'], frame_duration=[100,150], object_id=[['table']])])


def test_multiple_commands_have_separate_targets_and_capped_windows():
    segments = navigation_segments(annotation(), 30, 250, 3)
    assert [s['target'] for s in segments] == ['radio','table']
    assert [s['end_frame'] for s in segments] == [99,200]
    assert [s['start_frame'] for s in segments] == [0,100]


def test_ambiguous_targets_and_missing_boundary_rejected():
    data=annotation(); data['skill_annotation'][0]['object_id']=[['radio','table']]
    with pytest.raises(ValueError,match='Ambiguous'):
        navigation_segments(data,30,250,3)
    with pytest.raises(ValueError,match='Invalid'):
        navigation_segments(annotation(),30,149,3)


def test_censored_and_failed_records_not_treated_as_success():
    segment=navigation_segments(annotation(),30,250,3)[0]
    records=[segment_result(segment,frame,30,1,0,100) for frame in (0,60,99,None)]
    report=aggregate(records,5,[{'episode':'failed'}],1)
    assert report['counts']==dict(early=1,within_tolerance=1,late=1,not_detected=1)
    assert report['detected_fraction']==.75
    assert report['within_tolerance_fraction']==.25
    assert report['failed_episodes']==1
    assert report['detected_offset_median_s']==0
    assert aggregate([],1,[],1)['detected_fraction'] is None
