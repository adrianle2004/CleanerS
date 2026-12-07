"""Export ONE raw sensor frame from a .bag as a textured mesh PLY.

No accumulation, no ICP, no model: just what the camera measured at that
instant, written out by the RealSense SDK's own exporter. Rotate the result
in any viewer and the back of everything is missing -- that is the point.

    python tools/frame_ply.py captures/room07/scan/scan.bag out.ply [seconds]
"""
import sys, datetime
import pyrealsense2 as rs

bag = sys.argv[1]
out = sys.argv[2]
at  = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0   # seconds into the recording

cfg = rs.config()
rs.config.enable_device_from_file(cfg, bag, repeat_playback=False)
pipe = rs.pipeline()
prof = pipe.start(cfg)

play = prof.get_device().as_playback()
play.set_real_time(False)
if at > 0:
    play.seek(datetime.timedelta(seconds=at))

align  = rs.align(rs.stream.color)
thresh = rs.threshold_filter(0.2, 4.0)       # drop the near junk and the far noise

for _ in range(10):                          # let the seek settle
    frames = align.process(pipe.wait_for_frames())
    if frames.get_depth_frame() and frames.get_color_frame():
        break

depth = thresh.process(frames.get_depth_frame())
color = frames.get_color_frame()

pc = rs.pointcloud()
pc.map_to(color)
points = pc.calculate(depth)
points.export_to_ply(out, color)             # SDK writes a textured mesh
pipe.stop()
print('%s  <-  %s @ %.1fs  (%d points)' % (out, bag, at, points.size()))
