# tts_engine.py（修改后）
import pyttsx3
import threading
from queue import Queue


class TTS:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 1.0)
        self.queue = Queue()  # 语音任务队列
        self.thread = threading.Thread(target=self._process_queue, daemon=True)
        self.thread.start()  # 启动后台处理线程

    def _process_queue(self):
        """后台线程：持续处理队列中的语音任务"""
        while True:
            text = self.queue.get()  # 阻塞等待任务
            try:
                self.engine.say(text)
                self.engine.runAndWait()  # 在此处阻塞，但位于后台线程
            except Exception as e:
                print(f"[TTS错误] 播放失败: {e}")
            finally:
                self.queue.task_done()  # 标记任务完成

    def speak(self, text):
        """添加语音任务到队列（非阻塞）"""
        self.queue.put(text)
        print(f"[TTS] 任务已加入队列: {text[:30]}...")

    def stop(self):
        """停止引擎并等待队列清空"""
        self.queue.join()  # 等待所有任务完成
        self.engine.stop()