import threading
import time
import pyaudio
import vosk
import json
import numpy as np
import pyttsx3  # 离线TTS库
import sys


# 在WakeDetector的__init__中，替换原TTS初始化
from tts_engine import TTS  # 导入新TTS

class WakeDetector:
    def __init__(self, model_path="model/vosk-model-small-en-us-0.15"):
        self.running = False
        self.model = None
        self.recognizer = None
        self.p = None
        self.stream = None
        self.wake_word = "peter"  # 易识别关键词
        self.sample_rate = 16000
        self.model_path = model_path
        self.mic_index = None

        self.ocr_cooldown = 3.0  # OCR冷却时间
        self.ocr_last_time = 0  # 上次执行时间

        # 核心阈值配置
        self.volume_threshold = 50
        self.max_volume = 10000
        self.confidence_threshold = 0.8
        self.tts_engine = TTS()  # 使用新的TTS，避免主线程阻塞
        # 移除原有的_verify_tts_engine（因为新TTS在后台启动）
        self.should_shutdown = False  # 系统关闭信号
        self.shutdown_lock = threading.Lock()  # 保护关闭信号的线程锁

        self.trigger_depth = False  # 深度估计触发标志
        self.depth_result = None  # 存储深度估计结果
        self.depth_lock = threading.Lock()  # 保护深度结果的线程锁
        self.depth_processing = False  # 新增：标记是否正在处理深度估计，避免重复触发

        self.trigger_detection = False  # 目标检测触发标志
        self.detection_processing = False  # 目标检测处理中标记
        self.detection_lock = threading.Lock()  # 目标检测状态锁

        # OCR识别相关状态
        self.trigger_ocr = False  # OCR识别触发标志
        self.ocr_processing = False  # OCR处理中标记
        self.ocr_lock = threading.Lock()  # OCR状态锁
        self.ocr_processor = None  # 新增：OCR处理器实例

        # 【更新】功能关键词映射（code对应depth estimation）
        self.function_keywords = {
            "record": ["object detection"],  # record对应目标检测
            "check": ["scene understanding"],  # check对应场景理解
            "look": ["text recognition"],  # look对应文字识别
            "code": ["depth estimation"],  # code对应深度估计（已更新）
            "answer": ["free questions"],  # answer对应自由问答
            "close": ["shut down system"]  # close对应关闭系统
        }

        # 【更新】关键词与TTS播报文本映射（匹配新功能）
        self.keyword_tts_map = {
            "record": "OK, the object detection function is running",
            "check": "OK, the scene understanding function is running",
            "look": "OK, the text recognition function is running",
            "code": "OK, the depth estimation function is running",  # 已更新
            "answer": "OK, the free questions function is running",
            "close": "OK, the shut down system function is running, goodbye"
        }

        # 状态管理与线程安全机制（保持稳定版逻辑）
        self.is_awake = False  # 是否已被唤醒
        self.tts_lock = threading.Lock()  # TTS队列锁（音频线程添加任务用）
        self.tts_queue = []  # TTS任务队列
        self.tts_busy = False  # 标记是否正在播放TTS（避免主线程重复处理）


        self._load_model()
        self._init_recognizer()
        self._select_microphone()

    def _init_tts(self):
        """初始化离线TTS引擎（仅主线程执行）"""
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)  # 适中语速，保证清晰
            engine.setProperty('volume', 1.0)  # 最大音量
            voices = engine.getProperty('voices')

            # 发音人选择（优先美式英文，兜底默认发音人）
            selected_voice = None
            for voice in voices:
                if 'english' in voice.name.lower() and ('us' in voice.name.lower() or 'american' in voice.name.lower()):
                    selected_voice = voice.id
                    break
            if not selected_voice:
                selected_voice = voices[0].id if voices else None
                print(f"[调试] 未找到美式英文发音人，使用默认: {voices[0].name if voices else '无'}")

            if selected_voice:
                engine.setProperty('voice', selected_voice)
                print(f"[调试] 已选择发音人: {selected_voice}")

            print("[调试] TTS引擎初始化成功（主线程）")
            return engine
        except Exception as e:
            print(f"[错误] TTS引擎初始化失败: {str(e)}")
            print("紧急修复：安装对应依赖 ->")
            print("  Windows: pip install pyttsx3 pypiwin32")
            print("  Mac: pip install pyttsx3 pyobjc")
            print("  Linux: pip install pyttsx3 && sudo apt-get install espeak")
            exit(1)

    def _verify_tts_engine(self):
        """验证TTS引擎（主线程执行）"""
        try:
            print("[调试] 验证TTS引擎...")
            self.tts_engine.say("TTS engine is ready")
            self.tts_engine.runAndWait()
            print("[调试] TTS引擎验证通过")
        except Exception as e:
            print(f"[警告] TTS验证失败: {str(e)}")

    def _add_tts_task(self, text):
        self.tts_engine.speak(text)  # 直接添加到后台队列
        print(f"[TTS队列] 新增任务: {text[:30]}...")

    def _process_tts_queue(self):
        pass  # 无需处理，由TTS内部线程处理

    def _play_function_prompt(self):
        """【更新】功能提示语（明确code对应depth estimation，拆分短句）"""
        prompt_texts = [
            "If you need object detection, please reply record.",
            "If you need depth estimation, please reply code.",
            "If you need scene understanding, please reply check.",
            "If you need text recognition, please reply look.",
            "If you need free questions, please reply answer.",
            "If you want to shut down the system, please say close."
        ]
        for text in prompt_texts:
            self._add_tts_task(text)

        # 文字提示（同步更新对应关系）
        print("\n" + "=" * 60)
        print("[提示] 可回复关键词：")
        for keyword, functions in self.function_keywords.items():
            print(f"  - {keyword}: {', '.join(functions)}")
        print("=" * 60 + "\n")

    def _handle_user_reply(self, reply_text):
        """处理功能回复（播放更新后的定制TTS音频，保留日志占位符）"""
        reply = reply_text.strip().lower()
        if reply in self.function_keywords:
            functions = self.function_keywords[reply]
            # 保留日志占位符（供后续升级使用）
            print(f"\n[成功] 选择功能：{', '.join(functions)}")

            # 优先播放Sure
            self._add_tts_task("Sure")
            # 播放更新后的定制功能音频
            custom_tts = self.keyword_tts_map.get(reply, f"Starting {functions[0]}")
            self._add_tts_task(custom_tts)
            if reply == "code":
                with self.depth_lock:
                    if not self.depth_processing:  # 仅当未在处理时才触发
                        self.trigger_depth = True
                        print("[系统] 准备执行深度估计...")

                    else:
                        self._add_tts_task("Depth estimation is already running, please wait.")
                    # 新增：处理record关键词（目标检测）
            if reply == "record":
                with self.detection_lock:
                    if not self.detection_processing:
                        self.trigger_detection = True
                        print("[系统] 准备执行目标检测...")
                    else:
                        self._add_tts_task("Object detection is already running, please wait.")

            if reply == "look":
                with self.ocr_lock:
                    if not self.ocr_processing:
                        self.trigger_ocr = True
                        # 通知OCR处理器开始处理
                        if self.ocr_processor:
                            self.ocr_processor.set_trigger(True, self.set_ocr_result)
                        print("[系统] 准备执行文字识别...")
                    else:
                        self._add_tts_task("Text recognition is already running, please wait.")
            # 关闭系统逻辑
            # 修改_handle_user_reply方法中处理close的逻辑（约第170行）
            if reply == "close":
                print("[系统] 准备关闭...")
                # 移除原有定时器，改为设置关闭信号（确保TTS播放完成后再关闭）
                with self.shutdown_lock:
                    self.should_shutdown = True
                # 保留TTS播报，确保用户听到反馈
                self._add_tts_task("Sure")
                self._add_tts_task(self.keyword_tts_map[reply])
        else:
            # 无效关键词提示
            self._add_tts_task("Sorry, I didn't catch that. Please try again.")
            print(f"[提示] 无效关键词 '{reply_text}'，请重新回复")

    # 新增一个方法供主程序查询关闭状态
    def check_shutdown(self):
        with self.shutdown_lock:
            return self.should_shutdown

    # 添加处理深度估计结果的方法（在类中新增）
    def set_depth_result(self, msg):
        """由主程序调用，设置深度估计结果并触发语音播报"""
        with self.depth_lock:
            self.depth_result = msg
        # 根据结果类型播报对应的语音
        if "very close" in msg:
            self._add_tts_task("Warning: The items are very close to each other.")
        elif "medium distance" in msg:
            self._add_tts_task("Notice: The distance between the item and you is medium.")
        elif "empty" in msg:
            self._add_tts_task("Information: The area ahead is empty.")
        print(f"[深度估计反馈] {msg}")

    # 添加重置触发标志的方法（在类中新增）
    def reset_depth_trigger(self):
        with self.depth_lock:
            self.trigger_depth = False

    # 在set_depth_result方法下方添加目标检测结果处理方法
    def set_detection_result(self, detections):
        """处理目标检测结果并触发语音播报"""
        if not detections:
            msg = "No objects detected in the scene."
            self._add_tts_task(msg)
        else:
            objects = [det['label'] for det in detections]
            counts = {}
            for obj in objects:
                counts[obj] = counts.get(obj, 0) + 1
            # 构建统计信息
            stats = [f"{count} {obj}" + ("s" if count > 1 else "") for obj, count in counts.items()]
            msg = f"Detected {', '.join(stats)}."
            self._add_tts_task(f"Object detection complete. {msg}")
        print(f"[目标检测反馈] {msg}")

    # 添加处理OCR结果的方法
    def set_ocr_result(self, ocr_results):
        """处理OCR识别结果并触发语音播报"""
        if not ocr_results:
            msg = "No text detected in the image."
            self._add_tts_task(msg)
        else:
            texts = [result['text'] for result in ocr_results if result['confidence'] > 0.4]
            if not texts:
                msg = "No clear text detected."
                self._add_tts_task(msg)
            else:
                msg = "Detected text: " + ". ".join(texts)
                self._add_tts_task(f"Text recognition complete. {msg}")
        print(f"[OCR识别反馈] {msg}")

    # 添加重置OCR触发标志的方法
    def reset_ocr_trigger(self):
        with self.ocr_lock:
            self.trigger_ocr = False


    def _load_model(self):
        try:
            self.model = vosk.Model(self.model_path)
            print(f"[调试] Vosk模型加载成功（{self.model_path}）")
        except Exception as e:
            print(f"[错误] 模型加载失败: {str(e)}")
            print("提示：下载模型 -> https://alphacephei.com/vosk/models（选择small-en-us-0.15）")
            exit(1)

    def _init_recognizer(self):
        try:
            self.recognizer = vosk.KaldiRecognizer(self.model, self.sample_rate)
            self.recognizer.SetWords(True)
            print(f"[调试] 识别器初始化成功")
        except Exception as e:
            print(f"[错误] 识别器初始化失败: {str(e)}")
            exit(1)

    def _select_microphone(self):
        self.p = pyaudio.PyAudio()
        mic_count = self.p.get_device_count()
        print("\n[调试] 可用麦克风列表：")

        valid_mics = []
        for i in range(mic_count):
            try:
                dev_info = self.p.get_device_info_by_index(i)
                if dev_info['maxInputChannels'] > 0:
                    valid_mics.append((i, dev_info['name']))
                    print(f"  {i}: {dev_info['name']}")
            except:
                continue

        if not valid_mics:
            print("[错误] 无可用麦克风")
            exit(1)

        while True:
            try:
                selection = input("\n请输入麦克风序号: ")
                self.mic_index = int(selection)
                if any(i == self.mic_index for i, name in valid_mics):
                    selected_name = next(name for i, name in valid_mics if i == self.mic_index)
                    print(f"[调试] 已选择麦克风: {selected_name}")
                    break
                else:
                    print("无效序号，请重新输入")
            except ValueError:
                print("请输入数字序号")

    def _init_audio_stream(self):
        try:
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.mic_index,
                frames_per_buffer=3200,
                stream_callback=self._audio_callback,
                start=False
            )
            print("[调试] 音频流初始化成功，开启监听...")
            return True
        except Exception as e:
            print(f"[错误] 音频流创建失败: {str(e)}")
            return False

    def _levenshtein_distance(self, s1, s2):
        """编辑距离（模糊匹配关键词，提升识别容错率）"""
        matrix = [[0] * (len(s2) + 1) for _ in range(len(s1) + 1)]
        for i in range(len(s1) + 1): matrix[i][0] = i
        for j in range(len(s2) + 1): matrix[0][j] = j
        for i in range(1, len(s1) + 1):
            for j in range(1, len(s2) + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                matrix[i][j] = min(
                    matrix[i - 1][j] + 1, matrix[i][j - 1] + 1, matrix[i - 1][j - 1] + cost
                )
        return matrix[len(s1)][len(s2)]

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """音频回调（子线程，仅添加TTS任务，不执行播放）"""
        try:
            # 音频预处理
            audio_np = np.frombuffer(in_data, dtype=np.int16)
            volume = np.max(np.abs(audio_np))

            if volume < self.volume_threshold:
                return (in_data, pyaudio.paContinue)
            if volume > self.max_volume:
                print(f"[警告] 音频失真（音量: {volume}），请降低麦克风增益！")
                return (in_data, pyaudio.paContinue)

            # 识别逻辑
            if self.recognizer.AcceptWaveform(in_data):
                result = json.loads(self.recognizer.Result())
                full_text = result.get("text", "").strip().lower()
                words = result.get("result", [])

                if not full_text:
                    return (in_data, pyaudio.paContinue)

                # 过滤低置信度
                avg_confidence = np.mean([word["conf"] for word in words]) if words else 0
                if avg_confidence < self.confidence_threshold:
                    print(f"[低置信度] '{full_text}'（{avg_confidence:.2f}）- 忽略")
                    return (in_data, pyaudio.paContinue)

                print(f"[完整识别] 你说的是: '{full_text}'（置信度: {avg_confidence:.2f}）")

                # 状态逻辑
                if not self.is_awake:
                    # 唤醒词模糊匹配（允许1个字符误差）
                    if self.wake_word in full_text or self._levenshtein_distance(full_text, self.wake_word) <= 1:
                        print(f"[成功] 识别到唤醒词 '{self.wake_word}'，准备播放提示语...")
                        self.is_awake = True
                        self._play_function_prompt()
                else:
                    # 功能关键词模糊匹配（支持更新后的关键词）
                    matched_keyword = None
                    for keyword in self.function_keywords.keys():
                        if keyword in full_text or self._levenshtein_distance(full_text, keyword) <= 1:
                            matched_keyword = keyword
                            break
                    self._handle_user_reply(matched_keyword if matched_keyword else full_text)

            else:
                # 实时部分结果
                partial_text = json.loads(self.recognizer.PartialResult()).get("partial", "").strip().lower()
                if partial_text and len(partial_text) > 2:
                    print(f"[实时识别] 正在识别: '{partial_text}'")

        except Exception as e:
            print(f"[回调错误] {str(e)}")

        return (in_data, pyaudio.paContinue)

    def start_listening(self):
        if not self._init_audio_stream():
            return
        self.running = True
        self.stream.start_stream()
        print(f"\n[提示] 说 '{self.wake_word}'（英文）唤醒系统...")
        print(f"[提示] 识别差请：1.降低麦克风增益 2.在安静环境测试")

    def stop_listening(self):
        self.running = False
        # 播放关闭提示（主线程最后执行）
        try:
            self.tts_engine.say("System shutting down. Goodbye.")
            self.tts_engine.runAndWait()
        except:
            pass
        # 释放资源
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.p:
            self.p.terminate()
        print("\n[系统] 已停止，程序退出")


if __name__ == "__main__":
    # Windows编码修复
    if sys.platform == 'win32':
        import _locale

        _locale._getdefaultlocale = (lambda *args: ['en_US', 'utf8'])

    detector = WakeDetector()
    detector.start_listening()

    try:
        # 主线程循环：同时处理TTS队列和监听状态
        while detector.running:
            detector._process_tts_queue()  # 主线程处理TTS任务（关键！）
            time.sleep(0.2)  # 降低CPU占用，同时保证TTS响应速度
    except KeyboardInterrupt:
        print("\n\n[调试] 接收到退出信号（Ctrl+C）")
    finally:
        detector.stop_listening()