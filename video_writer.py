import cv2
import logging
import os
logger = logging.getLogger(__name__)


class VideoWriter(object):

    def __init__(self, base_dir="../res", fps=25, codec="mp4v"):
        if codec is None:
            self.fourcc = 0
        else:
            self.fourcc = cv2.VideoWriter_fourcc(*codec)
        self.fps = fps
        self.base_dir = base_dir
        self.out = None

    def _checkExistingDir(self, video_name):
        dir_name = os.path.join(self.base_dir, os.path.dirname(video_name))
        logger.debug("Dir of new video {}".format(dir_name))
        if not os.path.isdir(dir_name):
            os.makedirs(dir_name, exist_ok=True)

    def _initWriter(self, video_name, example_frame):
        video_name = os.path.join(self.base_dir, video_name)

        out = cv2.VideoWriter(filename="{}.mp4".format(video_name),
                              # apiPreference=cv2.CAP_GSTREAMER,
                              fourcc=self.fourcc,
                              fps=self.fps,
                              frameSize=(example_frame.shape[1],
                                         example_frame.shape[0]))
        self.out = out

    def write(self, video_name, video):
        self._checkExistingDir(video_name)

        self._initWriter(video_name, video[0])
        logger.debug("Start writing video {}".format(video_name))
        for image in video:
            self.out.write(image)
        self.release()
        logger.debug("Finish writing video {}".format(video_name))

    def release(self):
        self.out.release()
        self.out = None
        
    # Print the video writer parameters
    def print_params(self):
        print("Video writer params:")
        print("  Codec: {}".format(self.fourcc))
        print("  FPS: {}".format(self.fps))
