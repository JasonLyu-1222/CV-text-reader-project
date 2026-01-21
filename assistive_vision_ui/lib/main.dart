import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:flutter_mjpeg/flutter_mjpeg.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Assistive Vision',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        // 使用深色模式，符合视觉辅助工具的常用风格，且护眼
        brightness: Brightness.dark,
        primarySwatch: Colors.blue,
        scaffoldBackgroundColor: const Color(0xFF121212),
        useMaterial3: true,
      ),
      home: const DashboardPage(),
    );
  }
}

class DashboardPage extends StatefulWidget {
  const DashboardPage({super.key});

  @override
  State<DashboardPage> createState() => _DashboardPageState();
}

class _DashboardPageState extends State<DashboardPage> {
  // 【重要】后端地址配置
  // Windows/macOS 本地运行用 localhost
  // 真机/模拟器请改用局域网 IP，例如 'http://192.168.1.100:8000'
  final String baseUrl = 'http://localhost:8000';
  
  bool isSystemRunning = false;
  bool isListening = false;
  bool isSpeaking = false; // 系统是否正在说话
  Timer? _statusTimer;

  @override
  void initState() {
    super.initState();
    // 启动定时器，每2秒轮询一次系统状态
    _statusTimer = Timer.periodic(const Duration(seconds: 2), (timer) {
      _fetchStatus();
    });
  }

  @override
  void dispose() {
    _statusTimer?.cancel();
    super.dispose();
  }

  /// 获取后端状态 (Listening / Speaking)
  Future<void> _fetchStatus() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/status'));
      if (response.statusCode == 200) {
        final data = json.decode(response.body);
        if (mounted) {
          setState(() {
            isSystemRunning = true;
            isListening = data['listening'] ?? false;
            isSpeaking = data['is_speaking'] ?? false;
          });
        }
      }
    } catch (e) {
      // 连接失败
      if (mounted) {
        setState(() {
          isSystemRunning = false;
          isListening = false;
          isSpeaking = false;
        });
      }
    }
  }

  /// 发送指令给 Python 后端
  Future<void> sendCommand(String cmd) async {
    try {
      // 增加触觉反馈或简单的 UI 提示
      ScaffoldMessenger.of(context).hideCurrentSnackBar();
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Sending command: $cmd...'),
          duration: const Duration(milliseconds: 500),
          backgroundColor: Colors.blueGrey,
        ),
      );

      final response = await http.post(Uri.parse('$baseUrl/command/$cmd'));
      
      if (response.statusCode == 200) {
        // 命令发送成功
        print("Command sent success");
      } else {
         _showError('Server returned error: ${response.statusCode}');
      }
    } catch (e) {
      _showError('Failed to connect to backend.');
    }
  }

  void _showError(String msg) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), backgroundColor: Colors.red),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('AI Assistive Vision'),
        centerTitle: true,
        backgroundColor: Colors.black45,
        elevation: 0,
        actions: [
          // 关闭系统按钮
          IconButton(
            icon: const Icon(Icons.power_settings_new),
            color: Colors.redAccent,
            iconSize: 28,
            onPressed: () => _showShutdownDialog(),
            tooltip: 'Stop System',
          ),
          const SizedBox(width: 16),
        ],
      ),
      body: Column(
        children: [
          // --- 1. 视频流显示区域 ---
          Expanded(
            child: Container(
              margin: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: Colors.black,
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: isSpeaking ? Colors.orange : (isListening ? Colors.green : Colors.grey), 
                  width: 3
                ),
                boxShadow: [
                  BoxShadow(
                    color: isSpeaking ? Colors.orange.withOpacity(0.3) : Colors.black26,
                    blurRadius: 15,
                    spreadRadius: 2,
                  )
                ],
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(17),
                child: Stack(
                  alignment: Alignment.center,
                  children: [
                    // Mjpeg 视频流组件
                    Mjpeg(
                      isLive: isSystemRunning,
                      stream: '$baseUrl/video_feed',
                      fit: BoxFit.contain, // 保持比例，看到完整画面
                      error: (context, error, stack) {
                        return Center(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.videocam_off,
                                  color: Colors.grey[700], size: 64),
                              const SizedBox(height: 16),
                              Text(
                                'Waiting for Camera Connection...',
                                style: TextStyle(color: Colors.grey[500]),
                              ),
                              const SizedBox(height: 8),
                              Text(
                                'Check if main_api.py is running',
                                style: TextStyle(color: Colors.grey[700], fontSize: 12),
                              ),
                            ],
                          ),
                        );
                      },
                    ),
                    
                    // 状态角标 (左上角)
                    Positioned(
                      top: 12,
                      left: 12,
                      child: _buildStatusBadge(),
                    ),
                  ],
                ),
              ),
            ),
          ),

          // --- 2. 控制面板区域 ---
          Container(
            padding: const EdgeInsets.fromLTRB(20, 0, 20, 30),
            child: Column(
              children: [
                // 提示文本
                Text(
                  isSpeaking 
                      ? "System is Speaking (Mic Muted)" 
                      : (isListening ? "Listening for 'Peter'..." : "System Offline"),
                  style: TextStyle(
                    color: isSpeaking ? Colors.orangeAccent : Colors.grey,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.1,
                  ),
                ),
                const SizedBox(height: 20),
                
                // 按钮行
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    _buildCmdButton(
                      icon: Icons.view_in_ar,
                      label: "Objects",
                      color: Colors.purpleAccent,
                      cmd: "objects",
                      description: "Detect Items",
                    ),
                    _buildCmdButton(
                      icon: Icons.text_snippet_outlined,
                      label: "Read",
                      color: Colors.orangeAccent,
                      cmd: "read",
                      description: "Read Text",
                    ),
                    _buildCmdButton(
                      icon: Icons.straighten,
                      label: "Distance",
                      color: Colors.blueAccent,
                      cmd: "distance",
                      description: "Measure Depth",
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  /// 构建状态角标
  Widget _buildStatusBadge() {
    Color badgeColor;
    String badgeText;
    IconData badgeIcon;

    if (!isSystemRunning) {
      badgeColor = Colors.grey;
      badgeText = "OFFLINE";
      badgeIcon = Icons.cloud_off;
    } else if (isSpeaking) {
      badgeColor = Colors.orange;
      badgeText = "SPEAKING";
      badgeIcon = Icons.volume_up;
    } else if (isListening) {
      badgeColor = Colors.green;
      badgeText = "LISTENING";
      badgeIcon = Icons.mic;
    } else {
      badgeColor = Colors.blueGrey;
      badgeText = "STANDBY";
      badgeIcon = Icons.pause_circle_outline;
    }

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.black87,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: badgeColor, width: 1.5),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(badgeIcon, color: badgeColor, size: 14),
          const SizedBox(width: 6),
          Text(
            badgeText,
            style: TextStyle(
              color: badgeColor,
              fontWeight: FontWeight.bold,
              fontSize: 12,
            ),
          ),
        ],
      ),
    );
  }

  /// 构建圆形大按钮
  Widget _buildCmdButton({
    required IconData icon,
    required String label,
    required Color color,
    required String cmd,
    required String description,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Material(
          color: Colors.transparent,
          child: InkWell(
            onTap: () => sendCommand(cmd),
            borderRadius: BorderRadius.circular(40),
            splashColor: color.withOpacity(0.4),
            child: Container(
              width: 80,
              height: 80,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                gradient: LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: [
                    color.withOpacity(0.2),
                    color.withOpacity(0.1),
                  ],
                ),
                border: Border.all(color: color.withOpacity(0.5), width: 2),
                boxShadow: [
                  BoxShadow(
                    color: color.withOpacity(0.1),
                    blurRadius: 10,
                    spreadRadius: 2,
                  )
                ],
              ),
              child: Icon(icon, size: 36, color: color),
            ),
          ),
        ),
        const SizedBox(height: 12),
        Text(
          label,
          style: TextStyle(
            fontWeight: FontWeight.w600,
            fontSize: 16,
            color: Colors.grey[200],
          ),
        ),
        Text(
          description,
          style: TextStyle(
            fontSize: 10,
            color: Colors.grey[500],
          ),
        ),
      ],
    );
  }

  Future<void> _showShutdownDialog() async {
    return showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (BuildContext context) {
        return AlertDialog(
          title: const Text('Stop System?'),
          content: const Text('This will shut down the AI backend and stop voice recognition.'),
          actions: <Widget>[
            TextButton(
              child: const Text('Cancel'),
              onPressed: () => Navigator.of(context).pop(),
            ),
            TextButton(
              child: const Text('Stop', style: TextStyle(color: Colors.red)),
              onPressed: () {
                sendCommand('stop');
                Navigator.of(context).pop();
              },
            ),
          ],
        );
      },
    );
  }
}