"""Optional synchronized navigation review clips using the existing camera overlay."""
import subprocess


class SegmentVideo:
    def __init__(self, destination, segment, fps, *, stride=2, side=320):
        self.segment, self.fps, self.stride, self.side = segment, fps, stride, side
        self.path = destination / f"segment-{segment['segment_index']:03d}.mp4"
        self.log_path = self.path.with_suffix('.encoder.log')
        self.frames = 0

    def __enter__(self):
        self.log = self.log_path.open('w')
        try:
            self.encoder = subprocess.Popen(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'warning', '-nostdin',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{self.side*3}x{self.side+96}',
                '-r', str(self.fps/self.stride), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                '-threads', '2', '-preset', 'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(self.path)], stdin=subprocess.PIPE, stderr=self.log)
        except BaseException:
            self.log.close()
            raise
        return self

    def write(self, sim, robot, row, annotation):
        if (row['frame']-self.segment['start_frame']) % self.stride:
            return
        from .replay_video import render_frame
        picture = render_frame(sim, robot, dict(row, policy_nav_status=row['status']), annotation,
            self.segment['boundary_frame'], self.side, 16 if self.frames == 0 else 4)
        self.encoder.stdin.write(picture.tobytes())
        self.frames += 1

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.encoder.terminate()
            self.encoder.stdin.close()
            code = self.encoder.wait(timeout=60)
            if exc_type is None and code:
                raise RuntimeError(f'Video encoding failed: {self.log_path}')
        finally:
            if self.encoder.poll() is None:
                self.encoder.kill()
                self.encoder.wait()
            self.log.close()
        return False

    def metadata(self):
        return dict(path=self.path.name, fps=self.fps/self.stride, state_stride=self.stride,
                    frames=self.frames, start_frame=self.segment['start_frame'], end_frame=self.segment['end_frame'])
