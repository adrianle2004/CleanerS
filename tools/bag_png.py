"""Save the RGB and the colorized depth of one instant in a .bag.

    python tools/bag_png.py captures/room07/scan/scan.bag 8

Writes rgb_8.0s.png and depth_8.0s.png in the current directory. Add a third
argument to put them somewhere else.
"""
import sys, os, datetime
import numpy as np, cv2
import pyrealsense2 as rs

bag = sys.argv[1]
at  = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
out = sys.argv[3] if len(sys.argv) > 3 else '.'
os.makedirs(out, exist_ok=True)

cfg = rs.config()
rs.config.enable_device_from_file(cfg, bag, repeat_playback=False)
pipe = rs.pipeline()
prof = pipe.start(cfg)
play = prof.get_device().as_playback()
play.set_real_time(False)
if at > 0:
    play.seek(datetime.timedelta(seconds=at))

align = rs.align(rs.stream.color)
col   = rs.colorizer()                       # the Viewer's own depth colouring
for _ in range(10):
    frames = align.process(pipe.wait_for_frames())
    if frames.get_depth_frame() and frames.get_color_frame():
        break

rgb = np.asanyarray(frames.get_color_frame().get_data())
dep = np.asanyarray(col.colorize(frames.get_depth_frame()).get_data())
a = os.path.join(out, 'rgb_%.1fs.png'   % at)
b = os.path.join(out, 'depth_%.1fs.png' % at)
cv2.imwrite(a, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
cv2.imwrite(b, dep)
pipe.stop()
print(a); print(b)
