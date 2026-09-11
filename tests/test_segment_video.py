import json
import shutil
import subprocess

import pytest

from openpi.skill_data.segment_video import SegmentVideo


def test_video_stride_and_encoded_frame_count(tmp_path, monkeypatch):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('Video encoder tools unavailable')
    from PIL import Image
    from openpi.skill_data import replay_video
    calls=[]
    def render(sim, robot, row, annotation, boundary, side, iterations):
        calls.append((row['frame'],row['policy_nav_status'],iterations))
        return Image.new('RGB',(side*3,side+96),'blue')
    monkeypatch.setattr(replay_video,'render_frame',render)
    segment=dict(segment_index=2,start_frame=11,boundary_frame=14,end_frame=16)
    with SegmentVideo(tmp_path,segment,30,side=16) as video:
        for frame in range(11,17):
            video.write(None,None,dict(frame=frame,status='running'),{})
    assert calls==[(11,'running',16),(13,'running',4),(15,'running',4)]
    assert video.metadata()['frames']==3
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=nb_frames,r_frame_rate','-of','json',str(video.path)]))['streams'][0]
    assert probe['nb_frames']=='3'
    assert probe['r_frame_rate']=='15/1'
    subprocess.run(['ffmpeg','-v','error','-i',str(video.path),'-f','null','-'],check=True)


def test_resume_rejects_adding_video_to_nonvideo_run(tmp_path, monkeypatch):
    from openpi.skill_data import output_paths, navigation_statistics
    monkeypatch.setattr(output_paths,'OUTPUT_ROOT',tmp_path)
    run=tmp_path/'run';run.mkdir()
    (run/'settings.json').write_text(json.dumps(dict(video=False)))
    monkeypatch.setattr('sys.argv',['statistics','--output',str(run),'--resume','--prepare-only','--video'])
    with pytest.raises(SystemExit) as error:
        navigation_statistics.main()
    assert error.value.code==2
