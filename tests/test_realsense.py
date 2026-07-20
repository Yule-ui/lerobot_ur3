import pyrealsense2 as rs
import numpy as np
import cv2

# 用于测试相机的参数，YUle-UI

pipeline = rs.pipeline()

config = rs.config()

config.enable_stream(
    rs.stream.color,
    640,
    480,
    rs.format.bgr8,
    30
)

config.enable_stream(
    rs.stream.depth,
    640,
    480,
    rs.format.z16,
    30
)


pipeline.start(config)


align = rs.align(rs.stream.color)


try:

    while True:

        frames = pipeline.wait_for_frames()

        # 深度对齐RGB
        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()


        if not color_frame or not depth_frame:
            continue


        color = np.asanyarray(
            color_frame.get_data()
        )

        depth = np.asanyarray(
            depth_frame.get_data()
        )


        # 深度可视化
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(
                depth,
                alpha=0.03
            ),
            cv2.COLORMAP_JET
        )


        images = np.hstack(
            (color, depth_colormap)
        )


        cv2.imshow(
            "RGB + Depth",
            images
        )


        if cv2.waitKey(1) == ord('q'):
            break


finally:

    pipeline.stop()
    cv2.destroyAllWindows()