import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("export_radio", Path(__file__).parents[1] / "src/openpi/skill_data/export_radio.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def test_changed_terminal_goal_is_rejected():
    original = '(define (problem example) (:goal (and (toggled_on ?radio))))'
    exporter.validate_goal_identity(original, original)
    with pytest.raises(ValueError, match="changed"):
        exporter.validate_goal_identity(original, original.replace('toggled_on', 'open'))


def test_nested_bindings_and_unmapped_object():
    assert exporter.bind_objects([['radio_89', 'table_0']], {'radio_89': 'radio_1', 'table_0': 'table_1'}) == [['radio_1', 'table_1']]
    with pytest.raises(ValueError, match="no BDDL binding"):
        exporter.bind_objects(['unknown'], {})


def test_labels_are_not_invented_and_source_is_preserved():
    skill = {'skill_idx': 0, 'skill_description': ['move to'], 'object_id': [['radio_89']], 'frame_duration': [24, 816]}
    before = copy.deepcopy(skill)
    result = exporter.build_segments({'skill_annotation': [skill]}, {'object_bindings': {'radio_1': 'radio_89'}, 'action_count': 1000})
    assert result[0]['command'] == 'navigate_to'
    assert result[0]['outcome'] == 'not_evaluated'
    assert result[0]['atomic_bddl'] is None
    assert skill == before


def test_export_refuses_existing_destination(tmp_path):
    with pytest.raises(FileExistsError):
        exporter.export_task(tmp_path / 'raw', tmp_path / 'original.bddl', tmp_path)
